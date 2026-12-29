#include "frame_recording.hpp"
#include <opencv2/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <cstdlib>
#include <fstream>
#include <source_location>
#include <unistd.h>

namespace {
void check(bool condition,std::source_location where=std::source_location::current()) {
    if(!condition)throw std::runtime_error("Frame recording check failed at "+std::to_string(where.line()));
}
}
int main() {
    char pattern[]="/tmp/imca-record-XXXXXX";
    const char* dir=::mkdtemp(pattern);check(dir);
    const std::filesystem::path root(dir);
    try {
        std::ofstream(root/"config.yaml")<<"%YAML:1.0\n";
        for (const char* bad : {"", "-1", "0", "2abc", " 2", "18446744073709551616"}) {
            check(::setenv("EKF_RECORD_IMAGE_EVERY", bad, 1) == 0);
            bool rejected = false;
            try { ekf::FrameRecorder invalid(root,root/"config.yaml"); }
            catch (const std::invalid_argument&) { rejected = true; }
            check(rejected);
        }
        check(::setenv("EKF_RECORD_IMAGE_EVERY", "1", 1) == 0);
        ekf::FrameRecorder recorder(root,root/"config.yaml");
        ekf::CameraFrame frame;
        frame.sequence=9007199254740993ULL;frame.timestamp_ns=1797328800123456789ULL;
        frame.camera_ticks_100us=4294967295U;
        frame.clock_reset_count=3;
        frame.timestamp_regression_count=2;
        frame.latest_imu_device_ms=5.5f;
        frame.latest_imu_received_ns=9007199254740993ULL;
        frame.imu_history_count=256;
        frame.imu_oldest_mapped_ns=9007199254740993ULL;
        frame.imu_oldest_age_ns=-123456;
        frame.imu_history_span_ns=255000000;
        frame.latest_imu_mapped_ns=9007199254740991ULL;
        frame.width=8;frame.height=6;frame.bgr=cv::Mat(6,8,CV_8UC3,cv::Scalar(7,11,19));
        ekf::ProcessingRecord record;record.tracking_status="uninitialized";
        ekf::ArmorDetection d;d.confidence=.9f;d.keypoints={cv::Point2f{1,1},{1,4},{6,4},{6,1}};
        record.observation.raw_detections={d};record.observation.refined_detections={d};record.observation.pnp={std::nullopt};
        ekf::AimSample sample;sample.launch_ns=frame.timestamp_ns+50'000'000;sample.hit_ns=sample.launch_ns+200'000'000;
        sample.flight_seconds=.2;sample.projectile_speed=25;sample.target_position={5,0,0};record.aim={sample};
        recorder.write(frame,record);
        const auto stem=ekf::frame_key(frame.sequence,frame.timestamp_ns);
        cv::FileStorage fs((recorder.directory()/"frames"/(stem+".json")).string(),cv::FileStorage::READ);
        check(fs["sequence"].string()=="9007199254740993");
        check(fs["camera_ticks_100us"].string()=="4294967295" &&
              fs["clock_reset_count"].string()=="3" && fs["timestamp_regression_count"].string()=="2");
        check(!fs["sync_valid"].empty() && int(fs["sync_valid"])==0 && fs["gimbal_motion"].empty());
        check(double(fs["latest_imu_device_ms"])==5.5 &&
              fs["latest_imu_received_ns"].string()=="9007199254740993" &&
              fs["latest_imu_mapped_ns"].string()=="9007199254740991");
        check(int(fs["imu_history_count"])==256 &&
              fs["imu_oldest_mapped_ns"].string()=="9007199254740993" &&
              fs["imu_oldest_age_ns"].string()=="-123456" &&
              fs["imu_history_span_ns"].string()=="255000000");
        check(fs["timestamp_ns"].string()=="1797328800123456789");
        check(fs["raw_detections"].size()==1 && int(fs["pnp"][0]["accepted"])==0);
        check(fs["gimbal"]["aim"].size()==1);
        check(fs["gimbal"]["aim"][0]["hit_ns"].string()==std::to_string(sample.hit_ns));
        check(double(fs["gimbal"]["aim"][0]["projectile_speed"])==25);
        auto image=cv::imread((recorder.directory()/"frames"/(stem+".png")).string());
        check(cv::norm(image,frame.bgr,cv::NORM_INF)==0);
        bool rejected=false;try{recorder.write(frame,record);}catch(const std::exception&){rejected=true;}
        check(rejected);
        {
            ekf::AsyncFrameRecorder async(root/"async", root/"config.yaml");
            const auto original=frame.bgr.clone();
            frame.motion.emplace();
            async.write(frame,record);
            frame.motion.reset();
            frame.bgr.setTo(cv::Scalar::all(0));
            async.preview_csv("1,2,3\n");
            async.screenshot("test.jpg",original);
            async.finish();
            async.finish();
            cv::FileStorage saved_meta((async.directory()/"frames"/(stem+".json")).string(),cv::FileStorage::READ);
            check(int(saved_meta["sync_valid"])==1 && !saved_meta["gimbal_motion"].empty());
            check(std::filesystem::exists(async.directory()/"preview.csv"));
            check(std::filesystem::exists(async.directory()/"test.jpg"));
            bool closed=false;
            try { async.preview_csv("late"); } catch (const std::exception&) { closed=true; }
            check(closed);
            const auto saved=cv::imread((async.directory()/"frames"/(stem+".png")).string());
            check(cv::norm(saved,original,cv::NORM_INF)==0);
            frame.bgr=original;
        }
        {
            ekf::AsyncFrameRecorder failing(root/"async-error",root/"config.yaml");
            failing.screenshot("missing/screenshot.jpg",frame.bgr);
            bool propagated=false;
            try { failing.finish(); } catch (const std::exception&) { propagated=true; }
            check(propagated);
        }
        ekf::PnPConfig config{{1000,0,720,0,1000,540,0,0,1},{0,0,0,0,0},.135,.055,.25,5,16};
        const std::array<cv::Point3f,4> points{{{-.0629f,-.0298f,0},{-.0629f,.0298f,0},{.0629f,.0298f,0},{.0629f,-.0298f,0}}};
        std::vector<cv::Point2f> projected;const cv::Vec3d expected_rotation(.1,.3,-.2),expected_position(.2,.1,4);
        cv::projectPoints(std::vector<cv::Point3f>(points.begin(),points.end()),expected_rotation,expected_position,config.camera_matrix,config.distortion,projected);
        std::copy(projected.begin(),projected.end(),d.keypoints.begin());
        const auto calibrated=ekf::PnPSolver(config,points).solve(d);check(bool(calibrated));
        check(cv::norm(calibrated->pose.tvec-expected_position)<1e-4);
        check(calibrated->pose.pose_covariance.has_value());
        cv::Mat full(*calibrated->pose.pose_covariance),eigenvalues;
        check(cv::norm(full-full.t())<1e-10);cv::eigen(full,eigenvalues);
        check(eigenvalues.at<double>(5)>0);
        check(cv::norm(full(cv::Rect(3,0,3,3)))>1e-8);
        // A wrong planar mirror prior must not trap the solver in that basin.
        ekf::ArmorPose wrong_prior;
        wrong_prior.rvec={-.1,-.7,.2};wrong_prior.tvec=expected_position;
        const auto recovered=ekf::PnPSolver(config,points).solve(d,wrong_prior);
        check(bool(recovered));
        check(cv::norm(recovered->pose.tvec-expected_position)<1e-4);
        cv::Matx33d recovered_rotation, expected_matrix;
        cv::Rodrigues(recovered->pose.rvec,recovered_rotation);
        cv::Rodrigues(expected_rotation,expected_matrix);
        check(cv::norm(cv::Mat(recovered_rotation-expected_matrix))<1e-3);
        const auto nominal=ekf::PnPSolver(config).solve(d);
        check(!nominal||cv::norm(nominal->pose.tvec-expected_position)>.01);
        d.keypoints[2]=d.keypoints[0];check(!ekf::PnPSolver(config,points).solve(d));
    }catch(...){std::filesystem::remove_all(root);throw;}
    std::filesystem::remove_all(root);
}
