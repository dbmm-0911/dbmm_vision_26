#include "camera_transform.hpp"

#include <stdexcept>
#include <limits>

int main() {
    using namespace ekf;
    const CameraTransformConfig config{true, kOpticalToForwardLeftUp, {1, 0, 0}, 0.1};
    CameraCoordinates first(config), second(config);
    CameraFrame frame;
    frame.axis_origin = CameraPose{0, 0, {5, 0, 0}, {}};
    if (first.camera_transform(frame)) throw std::runtime_error("missing pose accepted");
    for (double bad : {0.0, std::numeric_limits<double>::quiet_NaN(),
                       std::numeric_limits<double>::infinity()}) {
        frame.gimbal_pose = CameraPose{0, 0, {}, {bad, 0, 0, 0}};
        if (first.camera_transform(frame)) throw std::runtime_error("invalid quaternion accepted");
    }
    frame.axis_origin->position[0] += 2;  // 拒绝的帧不能设置参考原点。
    frame.gimbal_pose = CameraPose{0, 0, {}, {2, 0, 0, 0}};
    const auto expect = [&](CameraCoordinates& stream, double x) {
        const auto t = stream.camera_transform(frame);
        if (!t || t->origin != cv::Vec3d(x, 0, 0) || t->rotation != kOpticalToForwardLeftUp)
            throw std::runtime_error("incorrect stream reference or camera offset");
    };
    expect(first, 1);
    frame.axis_origin->position[0] += 3;
    expect(first, 4);
    expect(second, 1);
    first.reset();
    expect(first, 1);

    const CameraTransformConfig offset{false, cv::Matx33d::eye(), {1, 0, 0}, 0.1};
    CameraCoordinates fixed(offset);
    const auto f = fixed.camera_transform({});
    if (!f || f->rotation != offset.optical_to_gimbal || f->origin != offset.camera_offset_m ||
        f->feedback_rotation() != kOpticalToForwardLeftUp || f->pivot_origin || f->muzzle_origin)
        throw std::runtime_error("fixed extrinsics or feedback axes");

    auto synced = offset;
    synced.use_synchronized_pose = true;
    CameraCoordinates moving(synced);
    const auto initial = moving.camera_transform(frame);
    if (!initial || initial->muzzle_origin) throw std::runtime_error("invented muzzle pose");
    frame.axis_origin->position[0] += 3;
    frame.gimbal_pose->orientation_wxyz = {1, 0, 0, 1};
    frame.muzzle_pose = CameraPose{0, 0, {2, 0, 1}, {}};
    const auto rotated = moving.camera_transform(frame);
    const cv::Matx33d quarter_turn{0,-1,0, 1,0,0, 0,0,1};
    if (!rotated || !rotated->muzzle_origin || !rotated->pivot_origin ||
        cv::norm(*rotated->pivot_origin - cv::Vec3d(3, 0, 0)) > 1e-12 ||
        cv::norm(*rotated->muzzle_origin - cv::Vec3d(3, 2, 1)) > 1e-12 ||
        cv::norm(rotated->origin - cv::Vec3d(3, 1, 0)) > 1e-12 ||
        cv::norm(rotated->rotation - quarter_turn) > 1e-12 ||
        cv::norm(rotated->feedback_rotation() - quarter_turn * kOpticalToForwardLeftUp) > 1e-12)
        throw std::runtime_error("pivot-relative muzzle or feedback rotation");
    auto fallback = *rotated;
    fallback.gimbal_rotation.reset();
    if (fallback.feedback_rotation() != fallback.rotation) throw std::runtime_error("feedback fallback");
}
