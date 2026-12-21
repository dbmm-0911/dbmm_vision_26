#include "frame_recording.hpp"
#include <cstdlib>
#include <chrono>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <opencv2/imgcodecs.hpp>

namespace ekf {
namespace {
template<class Container>
void array(cv::FileStorage& out, const char* key, const Container& data) {
    out << key << "[";
    for (const auto& value : data) out << static_cast<double>(value);
    out << "]";
}
template<int N> void vector(cv::FileStorage& out, const char* key, cv::Vec<double,N> value) {
    array(out,key,std::span(value.val,N));
}
template<int R,int C> void matrix(cv::FileStorage& out,const char* key,cv::Matx<double,R,C> value) {
    array(out,key,std::span(value.val,R*C));
}
void detections(cv::FileStorage& out,const char* key,const std::vector<ArmorDetection>& input) {
    out << key << "[";
    for (const auto& d : input) {
        out << "{" << "confidence" << d.confidence << "geometric_candidate" << int(d.geometric_candidate) << "light_refined" << int(d.light_refined) << "network_corner_fallback" << int(d.network_corner_fallback) << "light_color" << d.light_color;
        array(out,"box",std::array{d.box.x,d.box.y,d.box.width,d.box.height});
        out << "keypoints" << "[";
        for (auto p : d.keypoints) out << "[" << p.x << p.y << "]";
        out << "]";
        array(out,"keypoint_confidence",d.keypoint_confidence);
        if(d.network_keypoints){out << "raw_network_keypoints" << "[";for(auto p:*d.network_keypoints)out << "[" << p.x << p.y << "]";out << "]";}
        if(d.network_keypoint_confidence)array(out,"raw_network_keypoint_confidence",*d.network_keypoint_confidence);
        out << "corner_source" << (d.light_refined?"HSV":d.network_corner_fallback?"network_fallback":"network");
        out << "}";
    }
    out << "]";
}
void pose(cv::FileStorage& out,const char* key,const std::optional<SimulatorPose>& pose) {
    if (!pose) return;
    out << key << "{" << "sequence" << std::to_string(pose->sequence)
        << "timestamp_ns" << std::to_string(pose->timestamp_ns);
    array(out,"position",pose->position);array(out,"orientation_wxyz",pose->orientation_wxyz);
    out << "}";
}
void trajectory(cv::FileStorage& out,const char* key,const std::vector<GimbalState>& states) {
    out << key << "[";
    for (const auto& s : states) {out << "{";vector(out,"angle",s.angle);vector(out,"rate",s.rate);out << "}";}
    out << "]";
}
}  // namespace

std::string frame_key(std::uint64_t sequence,std::uint64_t ns) {
    std::ostringstream out;
    out << std::setfill('0') << std::setw(20) << sequence << '-' << std::setw(20) << ns;
    return out.str();
}

FrameRecorder::FrameRecorder(const std::filesystem::path& root,const std::filesystem::path& config) {
    const auto* mode=std::getenv("EKF_RECORD_METADATA_ONLY");
    images_=!mode||std::string(mode)!="1";
    if(const auto* every=std::getenv("EKF_RECORD_IMAGE_EVERY")){image_every_=std::stoull(every);if(!image_every_)throw std::invalid_argument("EKF_RECORD_IMAGE_EVERY must be positive");}
    auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    directory_=root/("ekf-"+std::to_string(ns));
    std::filesystem::create_directories(root);
    if (!std::filesystem::create_directory(directory_)) throw std::runtime_error("Recording session already exists");
    std::filesystem::create_directory(directory_/"frames");
    std::filesystem::copy_file(config,directory_/"config.yaml");
    // Keep resolved model paths in the original config; the exact original location is recorded.
    std::ofstream(directory_/"config-source.txt") << std::filesystem::absolute(config).string() << '\n';
    index_.open(directory_/"frames.jsonl");
    if (!index_) throw std::runtime_error("Cannot create recording index");
}

void FrameRecorder::write(const SimulatorFrame& frame,const ProcessingRecord& r) {
    const auto stem=frame_key(frame.sequence,frame.timestamp_ns);
    const auto json=directory_/"frames"/(stem+".json");
    if (std::filesystem::exists(json)) throw std::runtime_error("Duplicate recording frame");
    const auto image=directory_/"frames"/(stem+".png");
    // This method is called before any GUI overlay can modify frame.bgr.
    const bool save_image=images_&&frame.sequence%image_every_==0;
    if(save_image) {
    const auto temporary_image=directory_/"frames"/(stem+".tmp.png");
    if (!cv::imwrite(temporary_image.string(),frame.bgr)) throw std::runtime_error("Cannot record frame image");
    std::filesystem::rename(temporary_image,image);
    }
    const auto temp=directory_/"frames"/(stem+".tmp.json");
    cv::FileStorage out(temp.string(),cv::FileStorage::WRITE|cv::FileStorage::FORMAT_JSON);
    if (!out.isOpened()) throw std::runtime_error("Cannot record frame metadata");
    out << "schema_version" << 1 << "source" << "ekf-results" << "sequence" << std::to_string(frame.sequence)
        << "timestamp_ns" << std::to_string(frame.timestamp_ns) << "width" << int(frame.width) << "height" << int(frame.height)
        << "image" << (save_image?"frames/"+stem+".png":"") << "recording_mode" << (save_image?"png":"metadata_only") << "tracking_status" << r.tracking_status
        << "processing_finished_timestamp_ns" << std::to_string(r.processing_finished_timestamp_ns);
    pose(out,"axis_origin",frame.axis_origin);pose(out,"gimbal_pose",frame.gimbal_pose);pose(out,"camera_pose",frame.camera_pose);
    pose(out,"muzzle_pose",frame.muzzle_pose);
    detections(out,"raw_detections",r.raw_detections);detections(out,"refined_detections",r.refined_detections);
    out << "pnp" << "[";
    for (const auto& p : r.pnp) {
        out << "{" << "accepted" << int(p.has_value());
        if (p) {vector(out,"rvec",p->pose.rvec);vector(out,"tvec",p->pose.tvec);
            out << "reprojection_error_px" << p->pose.reprojection_error_px << "yaw_refined" << int(p->pose.yaw_refined) << "yaw_refinement_status" << p->pose.yaw_refinement_status << "unconstrained_reprojection_px" << p->pose.unconstrained_reprojection_px;
            if(p->pose.pose_covariance){out<<"pose_covariance_row_major"<<"[";for(double x:p->pose.pose_covariance->val)out<<x;out<<"]";}}
        out << "}";
    }
    out << "]" << "measurements" << "[";
    for (const auto& m : r.measurements) {
        out << "{";vector(out,"center",m.center);out << "quality" << m.quality;
        if (m.yaw) out << "yaw" << *m.yaw;
        if (m.rotation) matrix(out,"rotation",*m.rotation);
        if (m.position_covariance) matrix(out,"position_covariance",*m.position_covariance);
        if (m.pose_covariance) {out << "pose_covariance_row_major" << "[";for(double x:m.pose_covariance->val)out<<x;out<<"]";}
        out << "}";
    }
    out << "]" << "matches" << "[";
    for (auto m : r.matches) out << "{" << "observation" << int(m.observation) << "slot" << int(m.slot) << "}";
    out << "]";
    if (r.camera) {
        out << "camera" << "{";matrix(out,"optical_to_tracking",r.camera->rotation);vector(out,"origin",r.camera->origin);
        if (r.camera->pivot_origin) vector(out,"pivot_origin",*r.camera->pivot_origin);
        if (r.camera->muzzle_origin) vector(out,"muzzle_origin",*r.camera->muzzle_origin);
        if (r.camera->pivot_origin && frame.axis_origin)
            vector(out,"reference_origin_world",cv::Vec3d(frame.axis_origin->position.data())-*r.camera->pivot_origin);
        out << "}";
    }
    if (r.tracker) {
        out << "tracker" << "{" << "height_group" << r.tracker->height_group;
        array(out,"state",std::span(r.tracker->state.data(),kStateSize));
        out << "covariance_row_major" << "[";
        for (int i=0;i<kStateSize;++i) for(int j=0;j<kStateSize;++j) out << r.tracker->covariance(i,j);
        out << "]";vector(out,"tilt_rate",r.tracker->tilt_rate);out << "}";
    }
    out << "gimbal" << "{" << "command_timestamp_ns" << std::to_string(r.command_timestamp_ns)
        << "command_sent_timestamp_ns" << std::to_string(r.command_sent_timestamp_ns);
    out << "source_frame_timestamp_ns" << std::to_string(r.control_source_frame_ns)
        << "last_observation_timestamp_ns" << std::to_string(r.control_observation_ns);
    out << "fire_advice" << int(r.fire.fire) << "fire_reason" << r.fire.reason << "mechanical_reachable" << int(r.mechanical_reachable);
    vector(out,"fire_miss",r.fire.miss);vector(out,"fire_stddev",r.fire.stddev);
    if(r.camera&&r.camera->actuator){const auto& a=*r.camera->actuator;out << "actuator" << "{" << "following" << int(a.following) << "simulator" << int(a.simulator) << "fire_authorized" << int(a.fire_authorized) << "shots" << int(a.shots) << "hits" << int(a.hits) << "pitch_limit" << a.pitch_limit;vector(out,"joint_angle",a.local_angle);vector(out,"parent_wxyz",a.parent_wxyz);vector(out,"mount_wxyz",a.mount_wxyz);out << "}";}
    vector(out,"feedback_angle",r.feedback.angle);vector(out,"feedback_rate",r.feedback.rate);
    out << "reference_ms" << r.reference_ms << "muzzle_assumed_camera" << int(r.muzzle_assumed_camera) << "aim" << "[";
    for(const auto& sample:r.aim) {
        out << "{" << "slot" << sample.slot << "launch_ns" << std::to_string(sample.launch_ns)
            << "hit_ns" << std::to_string(sample.hit_ns) << "flight_seconds" << sample.flight_seconds
            << "residual_m" << sample.residual_m << "projectile_speed" << sample.projectile_speed << "gravity" << sample.gravity;
        vector(out,"muzzle_position",sample.muzzle_position);vector(out,"inherited_velocity",sample.inherited_velocity);
        vector(out,"target_position",sample.target_position);
        vector(out,"angle",sample.reference.angle);vector(out,"rate",sample.reference.rate);out << "}";
    }
    out << "]";
    if (r.command_angle) vector(out,"sent_command_angle",*r.command_angle);
    if (r.plan) {
        vector(out,"planned_command_angle",r.plan->command_angle);
        out << "recovering" << int(r.plan->recovering) << "pitch_limited" << int(r.plan->pitch_limited)
            << "iterations" << r.plan->iterations << "converged" << int(r.plan->converged)
            << "primal_residual" << r.plan->primal_residual << "dual_residual" << r.plan->dual_residual
            << "solve_ms" << r.plan->solve_ms;
        trajectory(out,"reference",r.plan->reference);trajectory(out,"predicted",r.plan->predicted);
    }
    out << "}";
    out.release();
    std::filesystem::rename(temp,json);
    index_ << "{\"sequence\":\"" << frame.sequence << "\",\"timestamp_ns\":\"" << frame.timestamp_ns
        << "\",\"record\":\"frames/" << stem << ".json\"}\n";
    index_.flush();
    if (!index_) throw std::runtime_error("Cannot commit recording index");
}
}  // namespace ekf
