#include "simulator_frame_reader.hpp"
#include "detail/simulator_protocol.hpp"
#include <atomic>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numbers>
#include <source_location>
#include <stdexcept>
#include <string>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace {
void check(bool ok, std::source_location loc = std::source_location::current()) {
    if (!ok) throw std::runtime_error("Gimbal IPC check failed at line "+std::to_string(loc.line()));
}
struct Fixture {
    std::filesystem::path dir;
    int fd = -1;
    ekf::detail::talos::MetadataLayout* meta = nullptr;
    Fixture() {
        char pattern[] = "/tmp/ekf-gimbal-XXXXXX";
        const auto path = ::mkdtemp(pattern);
        check(path != nullptr);
        dir = path;
        fd = ::open((dir/"meta").c_str(),O_RDWR|O_CREAT|O_EXCL,0600);
        check(fd >= 0 && ::ftruncate(fd,3712) == 0);
        auto* mapping = ::mmap(nullptr,3712,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);
        check(mapping != MAP_FAILED);
        meta = static_cast<ekf::detail::talos::MetadataLayout*>(mapping);
        meta->header.magic = ekf::detail::talos::kShmMagic;
        meta->header.version = 2;
        meta->header.image_width = 8;
        meta->header.image_height = 6;
        meta->gimbal_cmd.state = 1;
        meta->gimbal_cmd.write_index = 0;
        meta->gimbal_cmd.read_index = 2;
        std::ofstream pool(dir/"pool",std::ios::binary);
        const std::vector<char> pixels(8*6*3*3);
        pool.write(pixels.data(),pixels.size());
    }
    ~Fixture() {
        if (meta) ::munmap(meta,3712);
        if (fd >= 0) ::close(fd);
        std::filesystem::remove_all(dir);
    }
};
}  // namespace

int main() {
    using namespace ekf;
    using namespace ekf::detail::talos;
    Fixture fixture;
    SimulatorFrameReader reader({(fixture.dir/"meta").string(),(fixture.dir/"pool").string(),8,6,std::chrono::milliseconds(1)});
    const std::vector<unsigned char> before(reinterpret_cast<unsigned char*>(fixture.meta),
        reinterpret_cast<unsigned char*>(fixture.meta)+3712);
    auto& buffer = fixture.meta->gimbal_cmd;
    std::atomic_ref<std::uint8_t> state(buffer.state);
    constexpr double pi = std::numbers::pi;
    for (int i = 1; i <= 1000; ++i) {
        reader.command_gimbal(i,{0.25*pi,0.1*pi},4.2);
        // 使用与 Rust TripleBufferConsumer 相同的交换协议；跳过一部分消费验证覆盖旧命令。
        if (i%3 != 0 && i != 1000) continue;
        auto expected = state.load(std::memory_order_acquire);
        check((expected&kFlagNew) != 0);
        const auto index = expected&kIndexMask;
        check(state.compare_exchange_strong(expected,buffer.read_index,std::memory_order_acq_rel));
        buffer.read_index = index;
        const auto command = buffer.slots[index];
        check(command.timestamp_ns == static_cast<std::uint64_t>(i));
        check(std::abs(command.yaw_deg-45) < 1e-5 && std::abs(command.pitch_deg+18) < 1e-5);
        check(std::abs(command.distance_m-4.2) < 1e-5 && command.fire_advice == 0);
        // 仿真器 Ry(yaw)*Rx(-pitch_deg-90deg) 的局部 +Y，变换后应与视线方向一致。
        const double yaw = command.yaw_deg*pi/180, beta = (-command.pitch_deg-90)*pi/180;
        const cv::Vec3d world(-std::cos(yaw)*std::sin(beta),-std::sin(yaw)*std::sin(beta),std::cos(beta));
        const cv::Vec3d desired(std::cos(0.1*pi)*std::cos(0.25*pi),std::cos(0.1*pi)*std::sin(0.25*pi),std::sin(0.1*pi));
        check(cv::norm(world-desired) < 1e-6);
    }
    reader.command_gimbal(1001,{},-1);
    const auto index = state.load(std::memory_order_acquire)&kIndexMask;
    check(buffer.slots[index].distance_m == -1 && buffer.slots[index].fire_advice == 0);
    check(std::memcmp(before.data(),fixture.meta,1536) == 0);
    check(std::memcmp(before.data()+1728,reinterpret_cast<unsigned char*>(fixture.meta)+1728,3712-1728) == 0);
    bool refused=false;try{reader.command_gimbal(1002,{},1,true);}catch(const std::invalid_argument&){refused=true;}check(refused);
    const auto epoch=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    fixture.meta->runtime.timestamp_ns=epoch;fixture.meta->runtime.following=1;fixture.meta->runtime.telemetry_version=1;fixture.meta->runtime.capabilities=3;
    reader.command_gimbal(epoch+1000,{},1,true);const auto shot_index=state.load(std::memory_order_acquire)&kIndexMask;check(buffer.slots[shot_index].fire_advice==1);
    fixture.meta->runtime.capabilities=2;refused=false;try{reader.command_gimbal(epoch+2000,{},1,true);}catch(const std::invalid_argument&){refused=true;}check(refused);

}
