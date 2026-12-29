#include "thread_runtime.hpp"
#include "frame_recording.hpp"
#include <charconv>
#include <iostream>
#include <algorithm>
#include <cstdlib>
#include <chrono>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <opencv2/imgcodecs.hpp>

namespace ekf {
namespace {
constexpr int json_flags=cv::FileStorage::WRITE|cv::FileStorage::MEMORY|cv::FileStorage::FORMAT_JSON;

std::uint64_t capture_ns(const CameraFrame& frame) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(frame.captured_at.time_since_epoch()).count();
}

// OpenCV writes non-standard .Inf/.Nan tokens. Only replace unquoted numbers.
std::string json_text(cv::FileStorage& out) {
    auto text=out.releaseAndGetString();
    bool quoted=false;
    for (std::size_t i=0;i<text.size();++i) {
        if (quoted && text[i]=='\\') { ++i; continue; }
        if (text[i]=='"') quoted=!quoted;
        if (quoted) continue;
        if (text[i]=='\n' || text[i]=='\r') text[i]=' ';
        if (text[i]!='.') continue;
        if (text.compare(i,4,".Inf")==0 || text.compare(i,4,".Nan")==0) {
            if (i && text[i-1]=='-') text[i-1]=' ';
            text.replace(i,4,"null");
        }
    }
    return text;
}

void checked_file(const std::filesystem::path& path,const std::string& content) try {
    std::ofstream file;
    file.exceptions(std::ios::failbit|std::ios::badbit);
    file.open(path);
    file << content << '\n';
    file.close();
} catch (const std::ios_base::failure& e) {
    throw std::runtime_error("Cannot write "+path.string()+": "+e.what());
}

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
        out << "{" << "confidence" << d.confidence << "geometric_candidate" << int(d.geometric_candidate) << "light_refined" << int(d.light_refined) << "network_corner_fallback" << int(d.network_corner_fallback) << "light_color" << d.light_color << "armor_class" << armor_class_name(d.armor_class) << "class_confidence" << d.class_confidence;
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
void pose(cv::FileStorage& out,const char* key,const std::optional<CameraPose>& pose) {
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

FrameRecorder::FrameRecorder(const std::filesystem::path& root,const std::filesystem::path& config,bool video) : video_mode_(video) {
    const auto* mode=std::getenv("EKF_RECORD_METADATA_ONLY");
    images_=!mode||std::string(mode)!="1";
    if (const char* every = std::getenv("EKF_RECORD_IMAGE_EVERY")) {
        const auto end = every + std::char_traits<char>::length(every);
        const auto [ptr, error] = std::from_chars(every, end, image_every_);
        if (error != std::errc{} || ptr != end || !image_every_)
            throw std::invalid_argument("EKF_RECORD_IMAGE_EVERY must be a positive integer");
    }
    auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
    directory_=root/("ekf-"+std::to_string(ns));
    std::filesystem::create_directories(root);
    if (!std::filesystem::create_directory(directory_)) throw std::runtime_error("Recording session already exists");
    std::filesystem::create_directory(directory_/"frames");
    std::filesystem::copy_file(config,directory_/"config.yaml");
    // Keep resolved model paths in the original config; the exact original location is recorded.
    checked_file(directory_/"config-source.txt",std::filesystem::absolute(config).string());
    if (video_mode_ && images_) {
        video_.exceptions(std::ios::badbit|std::ios::failbit);
        video_.open(directory_/"raw.mjpg",std::ios::binary);
    }
    index_.open(directory_/"frames.jsonl");
    if (!index_) throw std::runtime_error("Cannot create recording index");
}

void FrameRecorder::write(const CameraFrame& frame,const ProcessingRecord& r) {
    const auto stem=frame_key(frame.sequence,frame.timestamp_ns);
    const auto json=directory_/"frames"/(stem+".json");
    if (std::filesystem::exists(json)) throw std::runtime_error("Duplicate recording frame");
    const auto image=directory_/"frames"/(stem+".png");
    // This method is called before any GUI overlay can modify frame.bgr.
    const bool save_image=needs_image(frame.sequence) && !video_mode_;
    const bool save_video=needs_image(frame.sequence) && video_mode_;
    std::vector<uchar> encoded;
    std::streamoff offset=0;
    if (save_video) {
        if (frame.bgr.empty() || frame.bgr.type()!=CV_8UC3 ||
            frame.bgr.cols!=int(frame.width) || frame.bgr.rows!=int(frame.height) ||
            !cv::imencode(".jpg",frame.bgr,encoded,{cv::IMWRITE_JPEG_QUALITY,92}))
            throw std::runtime_error("Cannot encode raw.mjpg sequence "+std::to_string(frame.sequence));
        offset=video_.tellp();
    }
    if(save_image) {
        const auto temporary_image=directory_/"frames"/(stem+".tmp.png");
        if (!cv::imwrite(temporary_image.string(),frame.bgr)) throw std::runtime_error("Cannot record frame image");
        std::filesystem::rename(temporary_image,image);
    }
    const auto temp=directory_/"frames"/(stem+".tmp.json");
    cv::FileStorage out("",json_flags);
    if (!out.isOpened()) throw std::runtime_error("Cannot record frame metadata");
    out << "schema_version" << 1 << "source" << "ekf-results" << "sequence" << std::to_string(frame.sequence)
        << "timestamp_ns" << std::to_string(frame.timestamp_ns) << "width" << int(frame.width) << "height" << int(frame.height)
        << "image" << (save_image?"frames/"+stem+".png":"") << "recording_mode" << (save_image?"png":save_video?"mjpeg":"metadata_only") << "tracking_status" << r.tracking_status
        << "processing_finished_timestamp_ns" << std::to_string(r.processing_finished_timestamp_ns);
    if (!save_image && !save_video) out << "image_skip_reason" << (images_?"sampling":"metadata_only");
    if (save_video) out << "video_index" << std::to_string(video_count_);
    out << "imu_query_steady_ns" << std::to_string(r.imu_query_ns)
        << "pose_valid" << int(frame.gimbal_pose.has_value()) << "dt_s" << r.dt_s
        << "capture_to_tracking_ms" << r.capture_to_tracking_ms << "inference_ms" << r.inference_ms
        << "classification_ms" << r.classification_ms << "pose_ms" << r.pose_ms;
    out << "capture_steady_ns" << std::to_string(std::chrono::duration_cast<std::chrono::nanoseconds>(
        frame.captured_at.time_since_epoch()).count());
    out << "camera_ticks_100us" << std::to_string(frame.camera_ticks_100us)
        << "camera_arrival_steady_ns" << std::to_string(std::chrono::duration_cast<std::chrono::nanoseconds>(
               frame.processing_started.time_since_epoch()).count())
        << "clock_reset_count" << std::to_string(frame.clock_reset_count)
        << "timestamp_regression_count" << std::to_string(frame.timestamp_regression_count)
        << "sync_valid" << int(frame.motion.has_value())
        << "latest_imu_device_ms" << frame.latest_imu_device_ms
        << "latest_imu_received_ns" << std::to_string(frame.latest_imu_received_ns)
        << "imu_history_count" << static_cast<int>(frame.imu_history_count)
        << "imu_oldest_mapped_ns" << std::to_string(frame.imu_oldest_mapped_ns)
        << "imu_oldest_age_ns" << std::to_string(frame.imu_oldest_age_ns)
        << "imu_history_span_ns" << std::to_string(frame.imu_history_span_ns)
        << "latest_imu_mapped_ns" << std::to_string(frame.latest_imu_mapped_ns);
    pose(out,"axis_origin",frame.axis_origin);pose(out,"gimbal_pose",frame.gimbal_pose);pose(out,"camera_pose",frame.camera_pose);
    pose(out,"muzzle_pose",frame.muzzle_pose);
    if (frame.motion) {
        const auto& motion = *frame.motion;
        const auto& v = motion.angular_velocity;
        const auto& a = motion.angular_acceleration;
        out << "gimbal_motion" << "{" << "device_timestamp" << motion.device_timestamp
            << "received_ns" << std::to_string(motion.received_ns)
            << "synchronized_ns" << std::to_string(motion.synchronized_ns)
            << "imu_query_ns" << std::to_string(motion.imu_query_ns)
            << "orientation_ns" << std::to_string(motion.orientation_ns)
            << "interpolation_end_ns" << std::to_string(motion.interpolation_end_ns);
        array(out, "angular_velocity_pyr", std::array{v.pitch, v.yaw, v.roll});
        array(out, "angular_acceleration_pyr", std::array{a.pitch, a.yaw, a.roll});
        out << "}";
    }
    detections(out,"raw_detections",r.observation.raw_detections);detections(out,"refined_detections",r.observation.refined_detections);
    out << "pnp_camera_available" << int(r.camera.has_value()) << "pnp" << "[";
    for (const auto& p : r.observation.pnp) {
        out << "{" << "accepted" << int(p.has_value());
        if (p) {vector(out,"rvec",p->pose.rvec);vector(out,"tvec",p->pose.tvec);
            out << "reprojection_error_px" << p->pose.reprojection_error_px << "yaw_refined" << int(p->pose.yaw_refined) << "yaw_refinement_status" << p->pose.yaw_refinement_status << "unconstrained_reprojection_px" << p->pose.unconstrained_reprojection_px;
            if(p->pose.pose_covariance){out<<"pose_covariance_row_major"<<"[";for(double x:p->pose.pose_covariance->val)out<<x;out<<"]";}}
        out << "}";
    }
    out << "]" << "measurements" << "[";
    for (const auto& m : r.measurements) {
        out << "{";vector(out,"center",m.center);out << "quality" << m.quality << "armor_class" << armor_class_name(m.armor_class) << "class_confidence" << m.class_confidence;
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
    out << "decision" << "{" << "state" << r.decision << "reason" << r.reason
        << "aim_mode" << r.aim_mode << "engage" << int(r.engage) << "reset" << int(r.reset);
    if (r.active_track_id) out << "active_track_id" << std::to_string(*r.active_track_id);
    const auto& pool=r.pool;
    out << "}" << "pool" << "{" << "assigned" << int(pool.assigned)
        << "associated" << int(pool.total_associated) << "recovered" << int(pool.recovered)
        << "spawned" << int(pool.spawned) << "expired" << int(pool.expired) << "merged" << int(pool.merged)
        << "divergence" << "[";
    for (auto reason:pool.divergence_reasons) out << reason;
    out << "]" << "tracks" << "[";
    for (const auto& t:pool.tracks) {
        out << "{" << "id" << std::to_string(t.id) << "class" << armor_class_name(t.armor_class)
            << "lifecycle" << track_lifecycle_name(t.lifecycle) << "phase_locked" << int(t.phase_locked)
            << "active_hypotheses" << int(t.active_hypotheses) << "hit_frames" << int(t.hit_frames)
            << "missed_frames" << int(t.missed_frames) << "coast_s" << t.coast_s
            << "matched" << int(t.matched_this_frame) << "class_switched" << int(t.class_switched)
            << "last_update_steady_ns" << std::to_string(t.last_update_ns);
        if (const auto it=r.phases.find(t.id); it!=r.phases.end()) {
            out << "height_group" << it->second.height_group << "yaw_rad" << it->second.yaw_rad
                << "yaw_rate_rad_s" << it->second.yaw_rate_rad_s;
        }
        if (std::isfinite(t.mean_nis)) out << "mean_nis" << t.mean_nis;
        vector(out,"center",t.center); vector(out,"velocity",t.velocity);
        out << "matches" << "[";
        for (auto m:t.matches) out << "{" << "observation" << int(m.observation) << "slot" << int(m.slot) << "}";
        out << "]" << "}";
    }
    out << "]" << "}";
    out << "gimbal" << "{" << "status" << r.control_status
        << "source_sequence" << std::to_string(r.control_sequence)
        << "tick_steady_ns" << std::to_string(r.control_tick_ns)
        << "feedback_valid" << int(r.feedback_valid) << "feedback_steady_ns" << std::to_string(r.feedback_ns)
        << "command_timestamp_ns" << std::to_string(r.command_timestamp_ns)
        << "command_sent_timestamp_ns" << std::to_string(r.command_sent_timestamp_ns);
    out << "source_frame_timestamp_ns" << std::to_string(r.control_source_frame_ns)
        << "last_observation_timestamp_ns" << std::to_string(r.control_observation_ns);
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
    checked_file(temp,json_text(out));
    if (save_video) {
        try {
            video_.write(reinterpret_cast<const char*>(encoded.data()),encoded.size());
            video_.flush();
        } catch (const std::ios_base::failure& e) {
            throw std::runtime_error("Cannot write raw.mjpg sequence "+std::to_string(frame.sequence)+": "+e.what());
        }
    }
    std::filesystem::rename(temp,json);
    index_ << "{\"sequence\":\"" << frame.sequence << "\",\"timestamp_ns\":\"" << frame.timestamp_ns
        << "\",\"capture_steady_ns\":\"" << capture_ns(frame)
        << "\",\"camera_ticks_100us\":\"" << frame.camera_ticks_100us << "\",\"video_index\":";
    if (save_video) index_ << video_count_++ << ",\"byte_offset\":\"" << offset << "\",\"byte_count\":" << encoded.size();
    else index_ << "null";
    index_ << ",\"record\":\"frames/" << stem << ".json\"}\n";
    index_.flush();
    if (!index_) throw std::runtime_error("Cannot commit recording index");
}
void FrameRecorder::close() {
    if (video_.is_open()) video_.close();
    index_.close();
    if (!index_) throw std::runtime_error("Cannot close frames.jsonl");
}

AsyncFrameRecorder::AsyncFrameRecorder(const std::filesystem::path& root,
                                       const std::filesystem::path& config,bool video)
    : recorder_(root,config,video), worker_([this] {
        try {
            imca::configure_thread("RECORDING");
            events_.exceptions(std::ios::failbit|std::ios::badbit);
            events_.open(directory()/"events.jsonl");
            for (;;) {
                Job item{};
                std::deque<std::function<void()>> batch;
                {
                    std::unique_lock lock(mutex_);
                    changed_.wait(lock,[&]{return closing_ || !queue_.empty() || !events_queue_.empty();});
                    if (queue_.empty() && events_queue_.empty()) break;
                    batch.swap(events_queue_);
                    if (!queue_.empty()) {
                        item=std::move(queue_.front());
                        queue_.pop_front();
                    }
                }
                for (auto& event:batch) event();
                if (!batch.empty()) events_.flush();
                if (item.run) item.run();
            }
            recorder_.close();
            events_.close();
            if (preview_.is_open()) {
                preview_.close();
                if (!preview_) throw std::runtime_error("Cannot close preview.csv");
            }
            std::ostringstream summary;
            summary << "{\"frames\":" << written_ << ",\"video_frames\":" << recorder_.video_count()
                    << ",\"dropped_jobs\":" << dropped_ << ",\"dropped_events\":" << dropped_events_ << "}";
            checked_file(directory()/"summary.json",summary.str());
            if (dropped_ || dropped_events_) std::cerr << "Recording queue overflow: " << summary.str() << '\n';
        } catch (const std::exception& e) {
            failed_=true;
            std::cerr << "Recording stopped in " << directory() << ": " << e.what() << '\n';
            std::lock_guard lock(mutex_);
            error_=std::current_exception();
            queue_.clear();
            events_queue_.clear();
        }
    }) {}
AsyncFrameRecorder::~AsyncFrameRecorder() { try { finish(); } catch (...) {} }
void AsyncFrameRecorder::write(const CameraFrame& frame,const ProcessingRecord& record) {
    if (!active()) return;
    CameraFrame copy=frame;
    copy.bgr=recorder_.needs_image(frame.sequence) ? frame.bgr.clone() : cv::Mat{};
    enqueue([this,copy=std::move(copy),record] {
        recorder_.write(copy,record);
        ++written_;
    },frame.sequence,capture_ns(frame));
}

void AsyncFrameRecorder::event_locked(std::function<void()> job) {
    if (closing_ || !active()) return;
    if (events_queue_.size()>=512) { ++dropped_events_; return; }
    events_queue_.push_back(std::move(job));
    changed_.notify_one();
}

void AsyncFrameRecorder::skipped_event(std::uint64_t seq,std::uint64_t stamp,std::string reason) {
    event_locked([this,seq,stamp,reason=std::move(reason)] {
        cv::FileStorage out("",json_flags);
        out << "type" << "skip" << "sequence" << std::to_string(seq)
            << "capture_steady_ns" << std::to_string(stamp) << "reason" << reason;
        events_ << json_text(out) << '\n';
    });
}
void AsyncFrameRecorder::metadata(const AppConfig& config,const std::filesystem::path& camera_config) {
    std::filesystem::copy_file(camera_config,directory()/"mind_camera.cfg");
    cv::FileStorage out("",json_flags);
    out << "schema_version" << 1 << "capture_clock" << "steady_clock"
        << "width" << config.camera_input.width << "height" << config.camera_input.height
        << "gimbal_enabled" << int(config.gimbal.enabled)
        << "classifier_enabled" << int(config.classifier.enabled)
        << "use_synchronized_pose" << int(config.camera.use_synchronized_pose)
        << "imu_to_camera_offset_ns" << std::to_string(config.camera_input.imu_to_camera_offset.count());
    matrix(out,"camera_matrix",config.pnp.camera_matrix);
    vector(out,"distortion",config.pnp.distortion);
    matrix(out,"optical_to_gimbal",config.camera.optical_to_gimbal);
    vector(out,"camera_offset_m",config.camera.camera_offset_m);
    checked_file(directory()/"session.json",json_text(out));
}

void AsyncFrameRecorder::skip(const CameraFrame& frame,std::string reason) {
    std::lock_guard lock(mutex_);
    skipped_event(frame.sequence,capture_ns(frame),std::move(reason));
}

void AsyncFrameRecorder::control(const ControlReport& r) noexcept {
    if (!active()) return;
    // Copy only scalar values. All formatting and disk access stays on the recorder.
    try {
        const auto reference=r.plan && !r.plan->reference.empty()
            ? std::optional(r.plan->reference.front().angle) : std::nullopt;
        const auto command=r.plan && r.command_ns ? std::optional(r.plan->command_angle) : std::nullopt;
        std::lock_guard lock(mutex_);
        event_locked([this,reference,command,tick=r.tick_steady_ns,seq=r.source_sequence,
                      frame=r.frame_ns,start=r.reference_start_ns,cmd=r.command_ns,sent=r.sent_ns,
                      feedback=r.feedback,valid=r.feedback_valid,motion=r.motion,status=r.status] {
            cv::FileStorage out("",json_flags);
            out << "type" << "control" << "tick_steady_ns" << std::to_string(tick)
                << "source_sequence" << std::to_string(seq) << "source_unix_ns" << std::to_string(frame)
                << "status" << status << "feedback_valid" << int(valid);
            if (motion) out << "imu_mapped_steady_ns" << std::to_string(motion->synchronized_ns)
                            << "imu_received_steady_ns" << std::to_string(motion->received_ns);
            if (valid) {
                vector(out,"feedback_rad",feedback.angle);
                vector(out,"feedback_rate_rad_s",feedback.rate);
            }
            if (reference) {
                out << "reference_start_unix_ns" << std::to_string(start);
                vector(out,"reference_rad",*reference);
            }
            if (command) {
                out << "command_unix_ns" << std::to_string(cmd) << "enqueued_unix_ns" << std::to_string(sent);
                vector(out,"command_rad",*command);
            }
            events_ << json_text(out) << '\n';
        });
    } catch (...) {
        ++dropped_events_;
    }
}

void AsyncFrameRecorder::enqueue(std::function<void()> job,std::uint64_t sequence,std::uint64_t stamp) {
    {
        std::lock_guard lock(mutex_);
        if (error_) return;
        if (closing_) throw std::runtime_error("Recording already closed");
        if (queue_.size()==8) {
            const auto& old=queue_.front();
            if (old.sequence) skipped_event(old.sequence,old.capture_ns,"queue_overflow");
            queue_.pop_front();
            ++dropped_;
        }
        queue_.push_back({std::move(job),sequence,stamp});
    }
    changed_.notify_one();
}
void AsyncFrameRecorder::preview_csv(std::string text) {
    enqueue([this,text=std::move(text)] {
        if (!preview_.is_open()) {
            preview_.open(directory()/"preview.csv");
            if (!preview_) throw std::runtime_error("Cannot open preview.csv");
            preview_ << "frame_ns,display_ns,solve_ms,index,launch_ns,slot,yaw_rad,pitch_rad,flight_s,residual_m,stationary_spin,center_displacement_m,mpc_yaw_rad,mpc_pitch_rad,mpc_yaw_rate,mpc_pitch_rate,mpc_ms,mpc_converged\n";
        }
        preview_ << text;
        preview_.flush();
        if (!preview_) throw std::runtime_error("Cannot write preview.csv");
    });
}
void AsyncFrameRecorder::screenshot(std::string filename,const cv::Mat& image) {
    enqueue([this,filename=std::move(filename),image=image.clone()] {
        if (!cv::imwrite((directory()/filename).string(),image))
            throw std::runtime_error("Cannot write screenshot");
    });
}
void AsyncFrameRecorder::finish() {
    std::lock_guard finish_lock(finish_mutex_);
    { std::lock_guard lock(mutex_); closing_=true; }
    changed_.notify_one();
    if (worker_.joinable()) worker_.join();
    std::lock_guard lock(mutex_);
    if (error_) std::rethrow_exception(error_);
}
} // namespace ekf
