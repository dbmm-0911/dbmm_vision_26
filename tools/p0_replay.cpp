#include "app_config.hpp"
#include "frame_recording.hpp"
#include "light_bar_refinement.hpp"
#include <opencv2/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <map>
#include <memory>
#include <set>

namespace {
using namespace ekf;
using Path=std::filesystem::path;
void require(bool ok,const std::string& message) {if(!ok) throw std::runtime_error(message);}
std::uint64_t integer(const cv::FileNode& n) {
    require(n.isString(),"IDs and timestamps must be decimal strings");
    const auto s=n.string();std::uint64_t value=0;
    const auto [end,error]=std::from_chars(s.data(),s.data()+s.size(),value);
    require(error==std::errc{} && end==s.data()+s.size(),"Invalid integer string");return value;
}
std::vector<double> values(const cv::FileNode& node,std::size_t count) {
    require(node.isSeq() && node.size()==count,"Invalid numeric array length");
    std::vector<double> result;
    for(auto n:node) {require(n.isInt()||n.isReal(),"Invalid numeric array element");
        const double v=double(n);require(std::isfinite(v),"Non-finite numeric array");result.push_back(v);}
    return result;
}
cv::Vec3d vec3(const cv::FileNode& n) {auto a=values(n,3);return {a[0],a[1],a[2]};}
cv::Matx33d mat3(const cv::FileNode& n) {auto a=values(n,9);return cv::Matx33d(a.data());}
std::array<cv::Vec3d,4> corners(const cv::FileNode& n) {
    require(n.isSeq()&&n.size()==4,"Invalid corner count");
    return {vec3(n[0]),vec3(n[1]),vec3(n[2]),vec3(n[3])};
}
Path safe_path(const Path& root,const std::string& name) {
    const Path p(name);require(!p.empty()&&!p.is_absolute(),"Dataset path must be relative");
    for(auto& part:p) require(part!="..","Dataset path escapes its directory");return root/p;
}
cv::FileStorage read(const Path& path) {
    cv::FileStorage fs(path.string(),cv::FileStorage::READ);
    require(fs.isOpened(),"Cannot read "+path.string());return fs;
}
std::vector<ArmorDetection> detections(const cv::FileNode& list) {
    require(list.isSeq(),"Missing recorded detections");std::vector<ArmorDetection> result;
    for(auto n:list) {
        ArmorDetection d;d.confidence=float(n["confidence"]);
        auto b=values(n["box"],4);d.box={int(b[0]),int(b[1]),int(b[2]),int(b[3])};
        require(n["keypoints"].size()==4,"Invalid detection corner count");
        auto conf=values(n["keypoint_confidence"],4);
        for(int i=0;i<4;++i) {auto p=values(n["keypoints"][i],2);d.keypoints[i]={float(p[0]),float(p[1])};d.keypoint_confidence[i]=float(conf[i]);}
        result.push_back(d);
    }return result;
}
struct Stats {
    std::vector<double> samples;
    void add(double v) {require(std::isfinite(v),"Non-finite error");samples.push_back(v);}
    void write(cv::FileStorage& out,const char* name) const {
        out<<name<<"{"<<"count"<<int(samples.size());
        if(!samples.empty()) {
            auto a=samples;std::sort(a.begin(),a.end());double sum=0,square=0;
            for(auto x:a){sum+=x;square+=x*x;}
            out<<"mean"<<sum/a.size()<<"rmse"<<std::sqrt(square/a.size())<<"p95"<<a[std::min(a.size()-1,std::size_t(std::ceil(.95*a.size())-1))]<<"max"<<a.back();
        }out<<"}";
    }
};
struct Geometry {
    cv::Vec3d center;
    cv::Matx33d rotation;
    std::array<cv::Point3f,4> model;
};
struct ProjectedPlate {
    std::string id;
    std::array<cv::Point2f,4> pixels;
    std::optional<std::array<cv::Point2f,4>> light_pixels;
    Geometry geometry;
};
double corner_rms(const ArmorDetection& detection,const std::array<cv::Point2f,4>& truth) {
    double sum=0;for(int i=0;i<4;++i) {auto d=detection.keypoints[i]-truth[i];sum+=d.dot(d);}return std::sqrt(sum/4);
}
Geometry geometry(const std::array<cv::Vec3d,4>& p,cv::Vec3d normal) {
    auto center=(p[0]+p[1]+p[2]+p[3])*.25;
    auto right=(p[3]+p[2]-p[0]-p[1]);right/=cv::norm(right);
    auto down=p[1]+p[2]-p[0]-p[3];down-=right*right.dot(down);down/=cv::norm(down);
    const auto inward=right.cross(down);
    require(cv::norm(normal)>0 && inward.dot(normal/cv::norm(normal))<-.99,"Corner order disagrees with outward normal");
    Geometry g{center,{right[0],down[0],inward[0],right[1],down[1],inward[1],right[2],down[2],inward[2]}, {}};
    for(int i=0;i<4;++i) {
        const auto local=g.rotation.t()*(p[i]-center);
        require(std::abs(local[2])<2e-5,"Marker is not planar");
        g.model[i]={float(local[0]),float(local[1]),0};
    }return g;
}
double orientation_error(cv::Matx33d a,cv::Matx33d b) {
    cv::Vec3d rv;cv::Rodrigues(a*b.t(),rv);return cv::norm(rv)*180/CV_PI;
}
} // namespace

int main(int argc,char**argv) {
    try {
        require(argc>=3,"Usage: p0_replay DATASET CONFIG [--vision | --results EKF_SESSION] [--output DIR]");
        const Path dataset=argv[1];const auto config=load_config(argv[2]);
        Path results,output=dataset/"validation";bool vision=false;
        for(int i=3;i<argc;++i) {
            const std::string option=argv[i];
            if(option=="--vision") vision=true;
            else if(option=="--results"&&i+1<argc)results=argv[++i];
            else if(option=="--output"&&i+1<argc)output=argv[++i];
            else throw std::runtime_error("Unknown or incomplete option: "+option);
        }
        require(!vision||results.empty(),"Choose --vision or --results");
        std::unique_ptr<ArmorPoseDetector> detector;
        if(vision){detector=std::make_unique<ArmorPoseDetector>(config.detector);detector->warm_up();}
        std::filesystem::create_directories(output);
        std::ofstream table(output/"geometry.csv");
        table<<"sequence,timestamp_ns,robot_id,plate_id,source,configured_accepted,configured_position_error_m,calibrated_position_error_m,calibrated_rotation_error_deg,calibrated_reprojection_px\n";
        std::ofstream tracking(output/"tracking.csv");
        tracking<<"sequence,timestamp_ns,valid_observations,matches,status,nearest_plate_error_m,snapshot_state_error\n";
        std::ofstream perception(output/"perception.csv");
        perception<<"sequence,timestamp_ns,detection,nearest_marker_id,raw_marker_corner_rms_px,refined_marker_corner_rms_px,refined_mesh_axis_rms_px,pnp_position_error_m,pnp_rotation_error_deg\n";
        std::ofstream snapshots(output/"replayed_states.jsonl");snapshots<<std::setprecision(17);
        std::ifstream index(dataset/"frames.jsonl");require(bool(index),"Missing frames.jsonl");
        PnPSolver configured_solver(config.pnp);
        RobotTracker tracker(config.tracker);PlateAssociation association(config.association);
        Stats configured_position,calibrated_position,calibrated_rotation,calibrated_reprojection,plate_error,state_error;
        Stats marker_width,marker_height,light_width,light_height,marker_light_endpoint_difference;
        Stats raw_corner_error,refined_corner_error,refined_light_error,pnp_position_error,pnp_rotation_error,camera_position_error,camera_rotation_error;
        std::map<std::string,std::array<cv::Point3f,4>> models;
        std::set<std::string> keys;
        std::string line,session;
        std::uint64_t previous_seq=0,previous_ns=0,last_processed_ns=0,last_update_ns=0;
        cv::Vec3d reference_origin{};bool reference_ready=false;
        int frames=0,gaps=0,paused=0,visible=0,geometry_rejected=0,configured_rejected=0,joined=0,missing_results=0,processed=0;
        int detected_count=0,observation_count=0,matched_count=0;
        while(std::getline(index,line)) {
            if(line.empty())continue;
            cv::FileStorage entry(line,cv::FileStorage::READ|cv::FileStorage::MEMORY|cv::FileStorage::FORMAT_JSON);
            const auto seq=integer(entry["sequence"]),ns=integer(entry["timestamp_ns"]);
            auto fs=read(safe_path(dataset,entry["record"].string()));
            require(int(fs["schema_version"])==1,"Unsupported frame schema");
            require(seq==integer(fs["sequence"])&&ns==integer(fs["timestamp_ns"]),"Frame/index sequence or timestamp mismatch");
            require(keys.insert(frame_key(seq,ns)).second,"Duplicate frame key");
            require(!frames||(seq>previous_seq&&ns>previous_ns),"Non-increasing frame sequence or capture time");
            const auto current_session=fs["session_id"].string();require(!current_session.empty(),"Missing session identity");
            if(frames)require(current_session==session,"Mixed recording sessions");else session=current_session;
            if(frames&&seq>previous_seq+1)gaps+=int(seq-previous_seq-1);
            previous_seq=seq;previous_ns=ns;++frames;
            if(double(fs["simulation_dt_s"])==0)++paused;
            const int width=int(fs["width"]),height=int(fs["height"]);require(width>0&&height>0,"Invalid frame size");
            const auto camera_node=fs["camera"];
            const auto rotation=mat3(camera_node["optical_to_world"]);
            require(cv::norm(cv::Mat(rotation.t()*rotation-cv::Matx33d::eye()))<1e-4&&std::abs(cv::determinant(rotation)-1)<1e-4,"Invalid camera rotation");
            const auto origin=vec3(camera_node["origin_world"]);
            auto frame_config=config.pnp;frame_config.camera_matrix=mat3(camera_node["intrinsics"]);
            auto dist=values(camera_node["distortion"],5);std::copy(dist.begin(),dist.end(),frame_config.distortion.val);
            // ProjectPoints supplies distortion consistently; the current simulator publishes zero.
            std::vector<cv::Vec3d> truth_centers;
            std::vector<ProjectedPlate> projected_plates;
            for(auto plate:fs["plates"]) {
                const auto p=corners(plate["corners_world"]);
                const auto normal=vec3(plate["normal_world"]);
                const auto g=geometry(p,normal);
                marker_width.add((cv::norm(p[3]-p[0])+cv::norm(p[2]-p[1]))*.5);
                marker_height.add((cv::norm(p[1]-p[0])+cv::norm(p[2]-p[3]))*.5);
                const auto light_node=plate["light_corners_world"];
                if(light_node.isSeq()) {
                    const auto lights=corners(light_node);
                    light_width.add(cv::norm((lights[0]+lights[1]-lights[2]-lights[3])*.5));
                    light_height.add((cv::norm(lights[1]-lights[0])+cv::norm(lights[2]-lights[3]))*.5);
                    for(int i=0;i<4;++i)marker_light_endpoint_difference.add(cv::norm(lights[i]-p[i]));
                }
                require(cv::norm(g.center-vec3(plate["center_world"]))<1e-4,"Plate center disagrees with corners");
                truth_centers.push_back(g.center);
                const auto id=plate["robot_id"].string()+":"+plate["plate_id"].string();
                require(!id.empty(),"Missing plate identity");
                const auto [model,inserted]=models.emplace(id,g.model);
                for(int i=0;i<4;++i) require(cv::norm(model->second[i]-g.model[i])<2e-5,"Plate local geometry changes between frames");
                if(normal.dot(origin-g.center)<=0)continue;
                std::vector<cv::Point3d> optical;bool in_front=true;
                for(auto point:p){auto v=rotation.t()*(point-origin);in_front &= v[2]>.1;optical.emplace_back(v[0],v[1],v[2]);}
                if(!in_front)continue;
                std::vector<cv::Point2d> projected;
                cv::projectPoints(optical,cv::Vec3d{},cv::Vec3d{},frame_config.camera_matrix,frame_config.distortion,projected);
                bool in_image=true;for(auto point:projected)in_image &= point.x>=0&&point.x<width&&point.y>=0&&point.y<height;
                if(!in_image)continue;
                ArmorDetection d;d.confidence=1;
                for(int i=0;i<4;++i)d.keypoints[i]={float(projected[i].x),float(projected[i].y)};
                if(std::abs(cv::contourArea(std::vector<cv::Point2f>(d.keypoints.begin(),d.keypoints.end())))<frame_config.min_armor_area_px)continue;
                ++visible;
                ProjectedPlate projected_plate{id,{},std::nullopt,g};
                std::copy(d.keypoints.begin(),d.keypoints.end(),projected_plate.pixels.begin());
                if(light_node.isSeq()) {
                    std::vector<cv::Point3d> optical_lights;
                    for(auto point:corners(light_node)) {auto v=rotation.t()*(point-origin);optical_lights.emplace_back(v[0],v[1],v[2]);}
                    std::vector<cv::Point2d> lights_projected;
                    cv::projectPoints(optical_lights,cv::Vec3d{},cv::Vec3d{},frame_config.camera_matrix,frame_config.distortion,lights_projected);
                    std::array<cv::Point2f,4> light_pixels;std::copy(lights_projected.begin(),lights_projected.end(),light_pixels.begin());
                    projected_plate.light_pixels=light_pixels;
                }
                projected_plates.push_back(projected_plate);
                const auto calibrated=PnPSolver(frame_config,model->second).solve(d);
                const auto configured=PnPSolver(frame_config).solve(d);
                if(!calibrated){++geometry_rejected;continue;}
                const double pe=cv::norm(rotation*calibrated->pose.tvec+origin-g.center);
                cv::Matx33d estimated;cv::Rodrigues(calibrated->pose.rvec,estimated);
                const double re=orientation_error(rotation*estimated,g.rotation);
                calibrated_position.add(pe);calibrated_rotation.add(re);calibrated_reprojection.add(calibrated->pose.reprojection_error_px);
                double ce=std::numeric_limits<double>::quiet_NaN();
                if(configured){ce=cv::norm(rotation*configured->pose.tvec+origin-g.center);configured_position.add(ce);}else ++configured_rejected;
                table<<seq<<','<<ns<<','<<plate["robot_id"].string()<<','<<plate["plate_id"].string()<<",asset-marker,"<<bool(configured)<<','<<ce<<','<<pe<<','<<re<<','<<calibrated->pose.reprojection_error_px<<'\n';
            }
            if(!vision&&results.empty())continue;
            std::vector<ArmorDetection> raw,unrefined;
            cv::FileStorage live;
            CameraTransform camera{rotation,origin,{}};
            if(!reference_ready){reference_origin=origin;reference_ready=true;}
            camera.origin-=reference_origin;
            if(!results.empty()) {
                const auto path=results/"frames"/(frame_key(seq,ns)+".json");
                if(!std::filesystem::exists(path)){++missing_results;continue;}
                live=read(path);require(seq==integer(live["sequence"])&&ns==integer(live["timestamp_ns"]),"EKF result frame mismatch");
                require(live["source"].string()=="ekf-results","Unsupported EKF result source");
                ++joined;raw=detections(live["refined_detections"]);
                unrefined=detections(live["raw_detections"]);
                if(live["camera"].empty()){tracking<<seq<<','<<ns<<",0,0,missing_pose,,\n";continue;}
                auto n=live["camera"];camera.rotation=mat3(n["optical_to_tracking"]);camera.origin=vec3(n["origin"]);
                if(!n["reference_origin_world"].empty())reference_origin=vec3(n["reference_origin_world"]);
                camera_position_error.add(cv::norm(camera.origin+reference_origin-origin));
                camera_rotation_error.add(orientation_error(camera.rotation,rotation));
            } else {
                require(fs["source"].string()=="talos-render","--vision requires rendered frames, not a geometry fixture");
                auto image=cv::imread(safe_path(dataset,fs["image"].string()).string());
                require(!image.empty()&&image.cols==width&&image.rows==height,"Missing or mismatched image");
                ArmorPoseDetector::PreparedInput input;DetectorTimings timing;detector->prepare(image,input,timing);
                raw=detector->infer(image,input,timing);unrefined=raw;refine_armor_keypoints(image,raw,config.detector.light_bar);
            }
            std::vector<PlateMeasurement> observations;
            detected_count+=int(raw.size());
            ObservationFrame observation_frame(config.camera);
            for(const auto& d:raw)if(auto o=configured_solver.solve(d)) {
                cv::Matx33d model;cv::Rodrigues(o->pose.rvec,model);
                observations.push_back(observation_frame.measurement(*o,camera,camera.rotation*model));
            }
            // Scoring only: this correspondence is never passed to the tracker or association.
            std::set<std::string> scored;
            for(std::size_t detection=0;detection<raw.size();++detection) {
                const ProjectedPlate* selected=nullptr;double best=100.;
                for(const auto& p:projected_plates)if(!scored.contains(p.id)) {
                    const double rms=corner_rms(raw[detection],p.pixels);if(rms<best){best=rms;selected=&p;}
                }
                if(!selected)continue;scored.insert(selected->id);refined_corner_error.add(best);
                double original=std::numeric_limits<double>::quiet_NaN(),light=original,pe=original,re=original;
                if(detection<unrefined.size()){original=corner_rms(unrefined[detection],selected->pixels);raw_corner_error.add(original);}
                if(selected->light_pixels){light=corner_rms(raw[detection],*selected->light_pixels);refined_light_error.add(light);}
                if(auto o=configured_solver.solve(raw[detection])) {
                    pe=cv::norm(camera.rotation*o->pose.tvec+camera.origin+reference_origin-selected->geometry.center);
                    cv::Matx33d estimated;cv::Rodrigues(o->pose.rvec,estimated);
                    re=orientation_error(camera.rotation*estimated,selected->geometry.rotation);
                    pnp_position_error.add(pe);pnp_rotation_error.add(re);
                }
                perception<<seq<<','<<ns<<','<<detection<<','<<selected->id<<','<<original<<','<<best<<','<<light<<','<<pe<<','<<re<<'\n';
            }
            const double dt=last_processed_ns ? (ns-last_processed_ns)*1e-9:0;last_processed_ns=ns;
            if(tracker.initialized()&&(ns-last_update_ns)*1e-9>config.track_timeout_seconds)tracker=RobotTracker(config.tracker);
            std::optional<PlateMatch> seed;std::vector<PlateMatch> matches;
            if(tracker.initialized())tracker.predict(dt);
            else if((seed=tracker.initialize(observations))){matches.push_back(*seed);last_update_ns=ns;}
            if(tracker.initialized()&&observations.size()>matches.size()) {
                const auto prediction=tracker.plates();const auto selected=association.match(tracker,observations,prediction,camera.origin,seed);
                if(!selected.empty()&&tracker.update(tracker.joint_observation(observations,prediction,selected))) {
                    matches.insert(matches.end(),selected.begin(),selected.end());last_update_ns=ns;
                }
            }
            ++processed;double error=std::numeric_limits<double>::quiet_NaN(),state_delta=error;
            observation_count+=int(observations.size());matched_count+=int(matches.size());
            if(tracker.initialized()&&!truth_centers.empty()) {
                // A geometric error metric only; nearest neighbours are not claimed to establish identity accuracy.
                double total=0;for(auto p:tracker.plates()) {
                    double nearest=std::numeric_limits<double>::infinity();
                    for(auto truth:truth_centers)nearest=std::min(nearest,cv::norm(p.center+reference_origin-truth));total+=nearest*nearest;
                }error=std::sqrt(total/4);plate_error.add(error);
            }
            if(live.isOpened()&&!live["tracker"].empty()&&tracker.initialized()) {
                auto expected=values(live["tracker"]["state"],kStateSize);state_delta=0;auto current=tracker.snapshot();
                for(int i=0;i<kStateSize;++i)state_delta=std::max(state_delta,std::abs(current->state[i]-expected[i]));state_error.add(state_delta);
            }
            tracking<<seq<<','<<ns<<','<<observations.size()<<','<<matches.size()<<','<<(tracker.initialized()?(seed?"initialized":(matches.empty()?"predicted":"updated")):"uninitialized")<<','<<error<<','<<state_delta<<'\n';
            snapshots<<"{\"sequence\":\""<<seq<<"\",\"timestamp_ns\":\""<<ns<<"\",\"state\":[";
            if(auto snapshot=tracker.snapshot())for(int i=0;i<kStateSize;++i)snapshots<<(i?",":"")<<snapshot->state[i];
            snapshots<<"]}\n";
        }
        require(frames>0&&visible>0,"Dataset has no valid visible geometry cases");
        if(!results.empty())require(joined>0,"No exact frame keys joined with EKF results");
        const bool passed=geometry_rejected==0&&!calibrated_position.samples.empty()&&
            *std::max_element(calibrated_position.samples.begin(),calibrated_position.samples.end())<.002&&
            *std::max_element(calibrated_rotation.samples.begin(),calibrated_rotation.samples.end())<.2&&
            (state_error.samples.empty()||*std::max_element(state_error.samples.begin(),state_error.samples.end())<1e-7);
        cv::FileStorage summary((output/"summary.json").string(),cv::FileStorage::WRITE|cv::FileStorage::FORMAT_JSON);
        summary<<"schema_version"<<1<<"geometry_passed"<<int(passed)<<"frames"<<frames<<"sequence_gaps"<<gaps<<"paused_frames"<<paused
            <<"visible_plates"<<visible<<"geometry_rejected"<<geometry_rejected<<"configured_rejected"<<configured_rejected
            <<"joined_results"<<joined<<"missing_results"<<missing_results<<"processed_frames"<<processed;
        summary<<"detections"<<detected_count<<"accepted_observations"<<observation_count<<"matches"<<matched_count
            <<"perception_status"<<(processed==0?"not_run":(observation_count==0?"no_valid_observations":"observations_available"));
        configured_position.write(summary,"configured_position_error_m");calibrated_position.write(summary,"calibrated_position_error_m");
        calibrated_rotation.write(summary,"calibrated_rotation_error_deg");calibrated_reprojection.write(summary,"calibrated_reprojection_px");
        plate_error.write(summary,"nearest_plate_error_m");state_error.write(summary,"recorded_state_replay_max_abs_error");
        marker_width.write(summary,"marker_width_m");marker_height.write(summary,"marker_height_m");
        light_width.write(summary,"light_axis_spacing_m");light_height.write(summary,"light_axis_length_m");
        marker_light_endpoint_difference.write(summary,"marker_to_mesh_axis_endpoint_distance_m");
        raw_corner_error.write(summary,"raw_marker_corner_rms_px");refined_corner_error.write(summary,"refined_marker_corner_rms_px");
        refined_light_error.write(summary,"refined_mesh_axis_corner_rms_px");pnp_position_error.write(summary,"vision_pnp_position_error_m");
        pnp_rotation_error.write(summary,"vision_pnp_rotation_error_deg");camera_position_error.write(summary,"synchronized_camera_position_error_m");
        camera_rotation_error.write(summary,"synchronized_camera_rotation_error_deg");
        summary.release();
        cv::FileStorage calibration((output/"calibration_models.json").string(),cv::FileStorage::WRITE|cv::FileStorage::FORMAT_JSON);
        calibration<<"schema_version"<<1<<"corner_order"<<"LT LB RB RT"<<"source"<<"asset-marker"<<"models"<<"[";
        for(const auto& [id,points]:models) {
            calibration<<"{"<<"id"<<id<<"object_points_m"<<"[";
            for(auto p:points)calibration<<"["<<p.x<<p.y<<p.z<<"]";
            calibration<<"]"<<"}";
        }
        calibration<<"]";
        std::cout<<frames<<" frames, "<<visible<<" visible marker cases, geometry "<<(passed?"PASS":"FAIL")<<"\n"<<(output/"summary.json")<<'\n';
        return passed?0:2;
    }catch(const std::exception& e){std::cerr<<"P0 validation failed: "<<e.what()<<'\n';return 1;}
}
