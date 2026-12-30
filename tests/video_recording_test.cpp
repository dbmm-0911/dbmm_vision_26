#include "frame_recording.hpp"
#include "app_config.hpp"
#include <opencv2/videoio.hpp>
#include <cstdlib>
#include <iostream>
#include <source_location>
#include <unistd.h>

namespace {
void check(bool ok,std::source_location where=std::source_location::current()) {
    if (!ok) throw std::runtime_error("video recording check line "+std::to_string(where.line()));
}
}
int main(int argc,char** argv) {
    namespace fs=std::filesystem;
    using namespace std::chrono;
    char pattern[]="/tmp/imca-video-XXXXXX";
    check(argc==3 || argc==4);
    const bool keep=argc>3;
    const fs::path root=keep ? argv[3] : ::mkdtemp(pattern);
    unsetenv("EKF_RECORD_METADATA_ONLY");
    unsetenv("EKF_RECORD_IMAGE_EVERY");
    ekf::AsyncFrameRecorder recorder(root,argv[1],true);
    recorder.metadata(ekf::load_config(argv[1]),argv[2]);
    const auto dir=recorder.directory();
    std::cout << dir << std::endl;
    ekf::CameraFrame f;
    f.width=320; f.height=240;
    f.bgr=cv::Mat(f.height,f.width,CV_8UC3);
    ekf::ProcessingRecord record;
    record.active_track_id=42;
    record.pool.tracks.emplace_back().id=42;
    record.phases[42]={2,0.5,3.0};
    record.observation.raw_detections.emplace_back().confidence=0.9f;
    record.observation.refined_detections=record.observation.raw_detections;
    record.observation.pnp.push_back(std::nullopt);
    record.decision="ACQUIRING";
    record.reason="test with \"quotes\"";
    const int ms[]={0,7,31,45};
    const int seq[]={1,2,5,6};
    for (int i=0;i<4;++i) {
        f.sequence=seq[i];
        f.timestamp_ns=1797328800123456789ULL+ms[i]*1000000;
        f.captured_at=steady_clock::time_point(nanoseconds(9007199254740993ULL)+milliseconds(ms[i]));
        f.camera_ticks_100us=1234+10*ms[i];
        f.bgr.setTo(cv::Scalar::all(30+50*i));
        if (i==1) {
            f.motion.emplace();
            f.motion->synchronized_ns=9007199261740993ULL;
            f.gimbal_pose=ekf::CameraPose{f.sequence,f.timestamp_ns,{},{1,0,0,0}};
        } else { f.motion.reset(); f.gimbal_pose.reset(); }
        recorder.write(f,record);
        f.bgr.setTo(cv::Scalar::all(255));
        if (i==1) {
            ekf::ControlReport tick;
            tick.source_sequence=f.sequence; tick.frame_ns=f.timestamp_ns;
            tick.tick_steady_ns=f.motion->synchronized_ns+12345;
            tick.status="synthetic";
            tick.reference_start_ns=f.timestamp_ns+20000000;
            tick.feedback_valid=true; tick.motion=f.motion;
            tick.plan.emplace(); tick.plan->reference.push_back({{0.1,0.2},{}});
            tick.plan->command_angle={0.3,0.4};
            tick.command_ns=f.timestamp_ns+13000; tick.sent_ns=tick.command_ns+400;
            recorder.control(tick);
            f.sequence=3;
            f.captured_at+=milliseconds(4);
            recorder.skip(f,"age");
        }
    }
    recorder.finish();
    recorder.finish();
    cv::VideoCapture video((dir/"raw.mjpg").string());
    std::ifstream index(dir/"frames.jsonl");
    std::string line;
    cv::Mat decoded;
    for (int i=0;i<4;++i) {
        check(video.read(decoded));
        check(decoded.size()==f.bgr.size() && cv::norm(decoded,cv::Mat(decoded.size(),CV_8UC3,
              cv::Scalar::all(30+50*i)),cv::NORM_INF)<=3);
        check(bool(std::getline(index,line)));
        cv::FileStorage row(line,cv::FileStorage::READ|cv::FileStorage::MEMORY|cv::FileStorage::FORMAT_JSON);
        check(int(row["video_index"])==i && row["sequence"].string()==std::to_string(seq[i]));
        check(row["capture_steady_ns"].string()==std::to_string(9007199254740993ULL+ms[i]*1000000));
        cv::FileStorage log((dir/row["record"].string()).string(),cv::FileStorage::READ);
        check(log["capture_steady_ns"].string()==row["capture_steady_ns"].string());
        check(log["video_index"].string()==std::to_string(i));
        check(int(log["sync_valid"])==(i==1) && log["gimbal_pose"].empty()==(i!=1));
        check(log["pool"]["tracks"][0]["id"].string()=="42");
    }
    check(!video.read(decoded) && !std::getline(index,line));
    std::ifstream events(dir/"events.jsonl");
    check(bool(std::getline(events,line)) && line.find("command_rad")!=std::string::npos);
    check(bool(std::getline(events,line)) && line.find("age")!=std::string::npos);

    setenv("EKF_RECORD_IMAGE_EVERY","2",1);
    ekf::AsyncFrameRecorder sparse(root,argv[1],true);
    check(sparse.directory()!=dir);
    const auto advance=[&] {
        f.captured_at+=milliseconds(10);
        f.timestamp_ns+=10000000;
        f.camera_ticks_100us+=100;
    };
    for (f.sequence=1;f.sequence<=4;++f.sequence) {
        advance();
        sparse.write(f,record);
    }
    sparse.finish();
    cv::VideoCapture sampled((sparse.directory()/"raw.mjpg").string());
    check(sampled.read(decoded) && sampled.read(decoded) && !sampled.read(decoded));
    setenv("EKF_RECORD_METADATA_ONLY","1",1);
    ekf::AsyncFrameRecorder metadata(root,argv[1],true);
    metadata.write(f,record);
    metadata.finish();
    check(!fs::exists(metadata.directory()/"raw.mjpg"));
    unsetenv("EKF_RECORD_METADATA_ONLY");
    unsetenv("EKF_RECORD_IMAGE_EVERY");
    ekf::AsyncFrameRecorder busy(root,argv[1],true);
    for (f.sequence=1;f.sequence<=200;++f.sequence) {
        advance();
        busy.write(f,record);
    }
    busy.finish();
    cv::FileStorage summary((busy.directory()/"summary.json").string(),cv::FileStorage::READ);
    check(int(summary["frames"])+int(summary["dropped_jobs"])==200);
    check(int(summary["dropped_events"])==0);
    std::ifstream drops(busy.directory()/"events.jsonl");
    int skipped=0;
    while (std::getline(drops,line)) {
        check(line.find("queue_overflow")!=std::string::npos);
        ++skipped;
    }
    check(skipped==int(summary["dropped_jobs"]));
    // Force a metadata write failure without modifying permissions or filling a disk.
    ekf::AsyncFrameRecorder disk(root,argv[1],true);
    fs::create_directory(disk.directory()/"frames"/(ekf::frame_key(f.sequence,f.timestamp_ns)+".tmp.json"));
    disk.write(f,record);
    try { disk.finish(); } catch (const std::exception&) {}
    check(!disk.active() && fs::file_size(disk.directory()/"frames.jsonl")==0);
    ekf::AsyncFrameRecorder bad(root,argv[1],true);
    f.bgr.release();
    bad.write(f,record);
    bool failed=false;
    try { bad.finish(); } catch (const std::exception&) { failed=true; }
    check(failed && !bad.active() && !fs::exists(bad.directory()/"summary.json"));
    bad.write(f,record);
    bool rejected=false;
    try { ekf::AsyncFrameRecorder invalid(dir/"frames.jsonl",argv[1],true); }
    catch (const fs::filesystem_error&) { rejected=true; }
    check(rejected);
    if (!keep) fs::remove_all(root);
}
