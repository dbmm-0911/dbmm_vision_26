// 模块：PnP 位姿估计。图像角点与灯条检测端点的物理坐标一一对应。
#include "pnp_solver.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
#include <stdexcept>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

namespace ekf {

void PnPConfig::project(cv::InputArray points, cv::OutputArray pixels,
                        cv::Vec3d rvec, cv::Vec3d tvec) const {
    cv::projectPoints(points, rvec, tvec, camera_matrix, distortion, pixels);
}

std::optional<cv::Point2d> PnPConfig::project_optical(const cv::Vec3d& point) const {
    if (!std::isfinite(point[0]) || !std::isfinite(point[1]) ||
        !std::isfinite(point[2]) || point[2] <= 0) return std::nullopt;
    const std::array<cv::Point3d, 1> points{cv::Point3d(point)};
    std::array<cv::Point2d, 1> pixels;
    project(points, pixels);
    if (!std::isfinite(pixels[0].x) || !std::isfinite(pixels[0].y)) return std::nullopt;
    return pixels[0];
}

namespace {
cv::Matx33d yaw_rotation(double yaw) {double c=std::cos(yaw),s=std::sin(yaw);return {c,-s,0,s,c,0,0,0,1};}
cv::Matx33d plate_mount(double pitch) {double c=std::cos(pitch),s=std::sin(pitch);return {0,s,-c,1,0,0,0,-c,-s};}
}
std::optional<YawFit> fit_plate_yaw(const ArmorDetection& detection,
    const std::array<cv::Point3f,4>& points,const cv::Vec3d& translation,
    const PnPConfig& config,const YawConstraint& constraint,double seed) {
    if(!std::isfinite(seed)||!std::isfinite(constraint.mount_pitch)||
       !std::isfinite(constraint.half_range)||constraint.half_range<=0||constraint.half_range>CV_PI||
       !cv::checkRange(cv::Mat(translation))||!cv::checkRange(cv::Mat(constraint.optical_from_level))||
       cv::norm(cv::Mat(constraint.optical_from_level.t()*constraint.optical_from_level-cv::Matx33d::eye()))>1e-5||
       std::abs(cv::determinant(constraint.optical_from_level)-1)>1e-5)return std::nullopt;
    const std::vector<cv::Point3f> model(points.begin(),points.end());
    const auto rotation=[&](double yaw){return constraint.optical_from_level*yaw_rotation(yaw)*plate_mount(constraint.mount_pitch);};
    const auto cost=[&](double yaw){const auto r=rotation(yaw);for(auto p:points)if((r*cv::Vec3d(p.x,p.y,p.z)+translation)[2]<=.01)return std::numeric_limits<double>::infinity();
        cv::Vec3d rv;cv::Rodrigues(r,rv);std::vector<cv::Point2f> pixels;config.project(model, pixels, rv, translation);
        double sum=0,weight=0;for(int i=0;i<4;++i){double w=std::clamp(double(detection.keypoint_confidence[i]),0.,1.);auto delta=pixels[i]-detection.keypoints[i];sum+=w*delta.dot(delta);weight+=w;}return weight>0?sum/weight:std::numeric_limits<double>::infinity();};
    constexpr int grid=180;const double lo=seed-constraint.half_range,hi=seed+constraint.half_range,step=(hi-lo)/grid;
    std::array<double,grid+1> costs;double best=std::numeric_limits<double>::infinity(),chosen=seed;
    for(int i=0;i<=grid;++i){costs[i]=cost(lo+i*step);if(costs[i]<best){best=costs[i];chosen=lo+i*step;}}
    // Refine every sampled local minimum, not a presumed globally unimodal cost.
    for(int i=1;i<grid;++i)if(costs[i]<=costs[i-1]&&costs[i]<=costs[i+1]){
        double a=lo+(i-1)*step,b=lo+(i+1)*step;
        for(int it=0;it<30;++it){double u=a+(b-a)/3,v=b-(b-a)/3;if(cost(u)<=cost(v))b=v;else a=u;}
        double yaw=(a+b)*.5,value=cost(yaw);if(value<best){best=value;chosen=yaw;}
    }
    if(!std::isfinite(best))return std::nullopt;
    YawFit fit;fit.yaw=chosen;fit.rms_px=std::sqrt(best);fit.boundary=std::min(chosen-lo,hi-chosen)<step*.5;cv::Rodrigues(rotation(chosen),fit.rvec);return fit;
}

PnPSolver::PnPSolver(PnPConfig config, std::optional<std::array<cv::Point3f,4>> points)
    : config_(config) {
    const float w = static_cast<float>(config.width_m/2), h = static_cast<float>(config.height_m/2);
    object_points_ = points.value_or(std::array<cv::Point3f,4>{{{-w,-h,0},{-w,h,0},{w,h,0},{w,-h,0}}});
    for (const auto& p : object_points_)
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) || std::abs(p.z)>1e-6)
            throw std::invalid_argument("PnP object points must be finite planar LT/LB/RB/RT points");
    std::vector<cv::Point2f> plane;
    for (const auto& p : object_points_) plane.emplace_back(p.x,p.y);
    if (!cv::isContourConvex(plane) || std::abs(cv::contourArea(plane))<1e-8)
        throw std::invalid_argument("Degenerate PnP object points");
}

std::optional<ArmorObservation> PnPSolver::solve(const ArmorDetection& detection,std::optional<ArmorPose> prior,std::optional<YawConstraint> yaw_constraint) const {
    const auto& model_points=object_points_;
    // 先筛除低置信度角点，以及面积过小或非凸的四边形，减少退化输入。
    std::vector<cv::Point2f> image_points;
    image_points.reserve(detection.keypoints.size());
    double confidence_sum = 0.0;
    for (std::size_t i = 0; i < detection.keypoints.size(); ++i) {
        const auto& point = detection.keypoints[i];
        const float confidence = detection.keypoint_confidence[i];
        if (!std::isfinite(point.x) || !std::isfinite(point.y) ||
            !std::isfinite(confidence) || confidence < config_.min_keypoint_confidence) {
            return std::nullopt;
        }
        image_points.push_back(point);
        confidence_sum += std::clamp(confidence, 0.0F, 1.0F);
    }
    if (!std::isfinite(detection.confidence) || detection.confidence <= 0.0F ||
        std::abs(cv::contourArea(image_points)) < config_.min_armor_area_px ||
        !cv::isContourConvex(image_points)) {
        return std::nullopt;
    }

    // 关键点顺序为左上、左下、右下、右上；相机坐标 +X 向右、+Y 向下、+Z 朝前。
    const std::vector<cv::Point3f> object_points(model_points.begin(),model_points.end());

    // rvec 和 tvec 将装甲板局部坐标变换到相机光学系。要求模型中心在相机前方。
    // A planar target has two pose branches. Always restart from both IPPE
    // hypotheses: a temporal initial guess alone can remain in the wrong basin
    // throughout a plate handover. Use history only to break subpixel ties.
    const bool valid_pitch_prior = yaw_constraint && yaw_constraint->prefer_pitch_branch &&
        std::isfinite(yaw_constraint->mount_pitch) &&
        std::isfinite(yaw_constraint->pitch_prior_sigma_rad) &&
        yaw_constraint->pitch_prior_sigma_rad > 0.0 &&
        cv::checkRange(cv::Mat(yaw_constraint->optical_from_level)) &&
        cv::norm(cv::Mat(yaw_constraint->optical_from_level.t() *
                         yaw_constraint->optical_from_level - cv::Matx33d::eye())) <= 1e-5 &&
        std::abs(cv::determinant(yaw_constraint->optical_from_level) - 1.0) <= 1e-5;
    cv::Vec3d rvec, tvec;
    double best_score = std::numeric_limits<double>::infinity();
    try {
        std::vector<cv::Mat> rotations, translations;
        cv::solvePnPGeneric(object_points, image_points, config_.camera_matrix,
                            config_.distortion, rotations, translations, false,
                            cv::SOLVEPNP_IPPE);
        for (std::size_t i = 0; i < rotations.size(); ++i) {
            cv::Vec3d r = rotations[i], t = translations[i];
            cv::solvePnPRefineLM(object_points, image_points, config_.camera_matrix,
                                 config_.distortion, r, t);
            if (!cv::checkRange(cv::Mat(r)) || !cv::checkRange(cv::Mat(t))) continue;
            cv::Matx33d rotation;
            cv::Rodrigues(r, rotation);
            bool positive_depth = true;
            for (auto point : model_points)
                positive_depth &= (rotation * cv::Vec3d(point.x, point.y, point.z) + t)[2] > 0;
            if (!positive_depth) continue;
            std::vector<cv::Point2f> projected;
            config_.project(object_points, projected, r, t);
            double score = 0;
            for (std::size_t j = 0; j < projected.size(); ++j) {
                const auto error = projected[j] - image_points[j];
                score += error.dot(error) / projected.size();
            }
            if (prior) {
                cv::Matx33d previous;
                cv::Rodrigues(prior->rvec, previous);
                cv::Vec3d delta;
                cv::Rodrigues(rotation * previous.t(), delta);
                // Bounded tie-breaker cannot override a materially better fit.
                score += .0025 * std::min(1., delta.dot(delta));
            }
            if (valid_pitch_prior) {
                // 在水平/重力系下用已知物理安装俯仰角先验区分 IPPE 双解，
                // 避免近正对视角下亚像素噪声将平面解翻入错误镜像分支。
                const cv::Matx33d level_rot = yaw_constraint->optical_from_level.t() * rotation;
                const cv::Vec3d level_normal = level_rot * cv::Vec3d(0, 0, -1);
                const double normal_pitch = std::asin(std::clamp(level_normal[2], -1.0, 1.0));
                const double pitch_err = normal_pitch - yaw_constraint->mount_pitch;
                const double scaled = pitch_err / yaw_constraint->pitch_prior_sigma_rad;
                score += scaled * scaled;
            }
            if (score < best_score) { best_score = score; rvec = r; tvec = t; }
        }
    } catch (const cv::Exception&) {
        return std::nullopt;
    }
    if (!std::isfinite(best_score)) return std::nullopt;

    const auto free_rvec=rvec;
    std::vector<cv::Point2f> free_pixels;config_.project(object_points, free_pixels, free_rvec, tvec);
    double free_error=0,free_weight=0;
    for(int i=0;i<4;++i){double w=std::clamp(double(detection.keypoint_confidence[i]),0.,1.);auto d=free_pixels[i]-image_points[i];free_error+=w*d.dot(d);free_weight+=w;}

    // 严格尊重 yaw_constraint->refine_yaw（由 PosePriors 统一执行支持轨与类别门控），不以全局开关 OR 绕过。
    const bool run_yaw_fit = yaw_constraint && yaw_constraint->refine_yaw;
    bool yaw_refined=false;
    std::string yaw_status=run_yaw_fit?"accepted":(config_.yaw_only_enabled&&!yaw_constraint?"missing_constraint":"disabled");
    if(run_yaw_fit){
        cv::Matx33d free_rotation;cv::Rodrigues(rvec,free_rotation);
        const auto local=yaw_constraint->optical_from_level.t()*free_rotation;
        const auto normal=local*cv::Vec3d(0,0,-1);double seed=std::atan2(normal[1],normal[0]);
        // Neither a neural yaw head nor target truth is available in this detector.
        auto fit=fit_plate_yaw(detection,model_points,tvec,config_,*yaw_constraint,seed);
        if(fit&&!fit->boundary&&fit->rms_px<=config_.max_reprojection_error_px){rvec=fit->rvec;yaw_refined=true;yaw_status="accepted";}
        else yaw_status=fit?(fit->boundary?"boundary_fallback":"residual_fallback"):"invalid_constraint_fallback";
    }
    // 将三维角点投回图像，用关键点置信度加权的均方根重投影误差验收解。
    std::vector<cv::Point2f> reprojected;
    config_.project(object_points, reprojected, rvec, tvec);
    // 权重只用于验收时的误差统计。上面的 solvePnP 使用通过阈值检查的四个角点。
    double weighted_squared_error = 0.0;
    double total_weight = 0.0;
    for (std::size_t i = 0; i < image_points.size(); ++i) {
        const double weight = std::clamp(detection.keypoint_confidence[i], 0.0F, 1.0F);
        const cv::Point2f residual = reprojected[i] - image_points[i];
        weighted_squared_error += weight * residual.dot(residual);
        total_weight += weight;
    }
    if (total_weight <= 0.0) {
        return std::nullopt;
    }
    const double reprojection_error = std::sqrt(weighted_squared_error / total_weight);
    if (!std::isfinite(reprojection_error) ||
        reprojection_error > config_.max_reprojection_error_px) {
        return std::nullopt;
    }

    ArmorObservation observation;
    observation.image_corners = detection.keypoints;
    observation.keypoint_confidence = detection.keypoint_confidence;
    observation.detection_confidence = detection.confidence;
    observation.pose = ArmorPose{
        rvec, tvec, reprojection_error,
        static_cast<double>(confidence_sum / image_points.size())};
    // Linearize pixels in the SAME tangent coordinates used by the EKF,
    // retaining translation/rotation correlations instead of a block-diagonal R.
    cv::Matx33d base_rotation;cv::Rodrigues(free_rvec,base_rotation);
    cv::Mat jacobian(8,6,CV_64F);
    constexpr double epsilon=1e-5;
    for(int axis=0;axis<6;++axis) {
        auto plus_t=tvec,minus_t=tvec;auto plus_r=free_rvec,minus_r=free_rvec;
        if(axis<3){plus_t[axis]+=epsilon;minus_t[axis]-=epsilon;}
        else {cv::Vec3d tangent{};tangent[axis-3]=epsilon;cv::Matx33d delta;
            cv::Rodrigues(tangent,delta);cv::Rodrigues(delta*base_rotation,plus_r);
            cv::Rodrigues(delta.t()*base_rotation,minus_r);}
        std::vector<cv::Point2d> plus,minus;
        std::vector<cv::Point3d> model;for(auto p:model_points)model.emplace_back(p);
        config_.project(model, plus, plus_r, plus_t);
        config_.project(model, minus, minus_r, minus_t);
        for(int k=0;k<4;++k){jacobian.at<double>(2*k,axis)=(plus[k].x-minus[k].x)/(2*epsilon);jacobian.at<double>(2*k+1,axis)=(plus[k].y-minus[k].y)/(2*epsilon);}
    }
    const double pixels=std::max(1.5,reprojection_error);
    cv::Mat information=jacobian.t()*jacobian/(pixels*pixels);
    // Weak regularization bounds numerical singularities; it is not a learned R.
    information+=cv::Mat::eye(6,6,CV_64F)*1e-6;
    cv::Mat covariance;cv::invert(information,covariance,cv::DECOMP_SVD);
    cv::Matx<double,6,6> full;
    for(int r=0;r<6;++r)for(int c=0;c<6;++c)full(r,c)=.5*(covariance.at<double>(r,c)+covariance.at<double>(c,r));
    // 按目标类别分别施加可配置的观测噪声下限，解耦普通四板车与前哨站。
    const bool is_outpost = detection.armor_class == ArmorClass::Outpost;
    const double pos_sigma = is_outpost ? config_.outpost_position_noise_floor_m
                                        : config_.position_noise_floor_m;
    const double rot_sigma = is_outpost ? config_.outpost_rotation_noise_floor_rad
                                        : config_.rotation_noise_floor_rad;
    const double pos_floor = pos_sigma * pos_sigma;
    const double rot_floor = rot_sigma * rot_sigma;
    for(int i=0;i<6;++i)full(i,i)+=i<3?pos_floor:rot_floor;
    if(!cv::checkRange(cv::Mat(full)))return std::nullopt;
    observation.pose.yaw_refined=yaw_refined;observation.pose.yaw_refinement_status=yaw_status;
    observation.pose.unconstrained_reprojection_px=std::sqrt(free_error/free_weight);
    if(yaw_refined)for(int i=3;i<6;++i)full(i,i)+=.03*.03; // support-plane/model uncertainty floor
    observation.pose.pose_covariance=full;
    cv::Matx33d position;for(int r=0;r<3;++r)for(int c=0;c<3;++c)position(r,c)=full(r,c);
    observation.pose.translation_covariance=position;
    return observation;
}

}  // namespace ekf
