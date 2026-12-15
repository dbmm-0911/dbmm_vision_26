#include "app_config.hpp"
#include "stationary_scenario.hpp"

#include <Eigen/Eigenvalues>
#include <array>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace ekf;
using namespace ekf::experiment;
constexpr double nan = std::numeric_limits<double>::quiet_NaN();

struct Moments {
    int n = 0;
    cv::Vec3d mean{}, m2{};
    double square = 0;
    void add(cv::Vec3d error) {
        ++n;
        const auto difference = error-mean;
        mean += difference*(1.0/n);
        for (int j=0;j<3;++j) m2[j] += difference[j]*(error[j]-mean[j]);
        square += error.dot(error);
    }
    cv::Vec3d deviation() const {
        cv::Vec3d result{};
        for (int j=0;j<3;++j) result[j] = std::sqrt(std::max(0.0,m2[j]/std::max(1,n)));
        return result;
    }
    double rmse() const { return std::sqrt(square/std::max(1,n)); }
};

struct Metrics {
    Moments current, future, moving;
    int stationary_samples=0, false_static=0, motion_samples=0;
    double first_entry=nan, release_delay=nan, reentry_delay=nan;
    std::size_t constraints=0;
};

void vector(std::ostream& out,cv::Vec3d p) { for (double x : p.val) out << ',' << x; }

std::array<Metrics,2> run(const TrackerConfig& config, const Scenario& scenario, unsigned seed,
                         std::ostream* trace, bool check_covariance) {
    auto disabled=config, enabled=config;
    disabled.stationary.enabled=false;
    enabled.stationary.enabled=true;
    std::array trackers{RobotTracker(disabled),RobotTracker(enabled)};
    ObservationSource source(config,scenario,seed);
    const auto observe = [&](double time) {
        auto observations=source.sample(time);
        if (scenario.two_plates) observations.push_back(source.sample(time,1).front());
        return observations;
    };
    std::vector<PlateMatch> matches{{0,0}};
    if (scenario.two_plates) matches.push_back({1,1});
    const auto initial=observe(0);
    for (auto& tracker : trackers)
        if (!tracker.initialize(initial)) throw std::runtime_error("Failed to initialize A/B tracker");
    std::array<Metrics,2> metrics;
    double t=0;
    int frame=0;
    while (t<15-1e-9) {
        constexpr std::array intervals{1.0/30,1.0/90,1.0/60,1.0/60};
        const double dt=scenario.irregular ? intervals[frame%intervals.size()] : 1.0/60;
        t += dt;
        ++frame;
        const auto observations=observe(t);
        const auto truth=truth_at(scenario,t,source.origin());
        const auto future_truth=truth_at(scenario,t+1,source.origin());
        const bool moving=cv::norm(truth.velocity)>0.04 || scenario.rotating;
        const bool evaluate=scenario.stop_move_stop ? (t>=10 && t<14) : t>=5;
        for (std::size_t variant=0;variant<trackers.size();++variant) {
            auto& tracker=trackers[variant];
            auto& m=metrics[variant];
            tracker.predict(dt);
            if (!tracker.update(tracker.joint_observation(observations,tracker.plates(),matches)))
                throw std::runtime_error("A/B observation was rejected");
            if (evaluate) {
                m.current.add(tracker.center()-truth.center);
                m.future.add(tracker.center(1)-future_truth.center);
                m.stationary_samples += tracker.stationary();
            }
            if (moving) {
                m.moving.add(tracker.center()-truth.center);
                ++m.motion_samples;
                m.false_static += tracker.stationary();
            }
            if (tracker.stationary() && std::isnan(m.first_entry)) m.first_entry=t;
            if (scenario.stop_move_stop && variant==1) {
                if (t>=5 && !tracker.stationary() && std::isnan(m.release_delay)) m.release_delay=t-5;
                if (t>=8.5 && tracker.stationary() && std::isnan(m.reentry_delay)) m.reentry_delay=t-8.5;
            }
            if (check_covariance && frame%120==0) {
                const auto covariance=tracker.covariance_for(RobotCovariance::Identity(),RobotCovariance::Zero());
                const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigen(covariance);
                if (!covariance.allFinite() || (covariance-covariance.transpose()).norm()>1e-10 ||
                    eigen.info()!=Eigen::Success || eigen.eigenvalues().minCoeff() < -1e-10)
                    throw std::runtime_error("Invalid EKF covariance after zero-motion update");
            }
        }
        if ((scenario.slow_motion || scenario.rotating) && cv::norm(trackers[0].center()-trackers[1].center()) != 0)
            throw std::runtime_error("Inactive constraints changed the moving-target baseline");
        if (trace) {
            *trace << scenario.name << ',' << seed << ',' << t;
            vector(*trace,truth.center);
            vector(*trace,observations[0].center);
            for (const auto& tracker : trackers) vector(*trace,tracker.center());
            vector(*trace,future_truth.center);
            for (const auto& tracker : trackers) vector(*trace,tracker.center(1));
            for (const auto& tracker : trackers) vector(*trace,tracker.velocity());
            *trace << ',' << trackers[1].stationary() << ',' << moving << ',' << evaluate << '\n';
        }
    }
    for (std::size_t i=0;i<trackers.size();++i) metrics[i].constraints=trackers[i].zero_motion_updates();
    if (metrics[0].constraints) throw std::runtime_error("Baseline unexpectedly received a zero-motion constraint");
    return metrics;
}

void write_summary(std::ostream& out,const Scenario& s,unsigned seed,const std::array<Metrics,2>& metrics) {
    for (std::size_t i=0;i<metrics.size();++i) {
        const auto& m=metrics[i];
        out << s.name << ',' << seed << ',' << (i ? "stationary_zupt" : "baseline")
            << ',' << s.position_sigma << ',' << s.rotation_sigma << ',' << m.current.n;
        vector(out,m.current.deviation()*1000);
        out << ',' << cv::norm(m.current.deviation())*1000 << ',' << cv::norm(m.current.mean)*1000 << ',' << m.current.rmse()*1000;
        vector(out,m.future.deviation()*1000);
        out << ',' << cv::norm(m.future.deviation())*1000 << ',' << m.future.rmse()*1000
            << ',' << double(m.stationary_samples)/m.current.n << ',' << m.first_entry << ',' << m.release_delay
            << ',' << m.reentry_delay << ',' << m.constraints << ',' << m.moving.rmse()*1000
            << ',' << (m.motion_samples ? double(m.false_static)/m.motion_samples : 0) << '\n';
    }
}

void verify(const Scenario& scenario,const std::array<Metrics,2>& metrics,unsigned seed) {
    const auto& off=metrics[0];
    const auto& on=metrics[1];
    const double current_ratio=cv::norm(on.current.deviation())/std::max(1e-12,cv::norm(off.current.deviation()));
    const double future_ratio=cv::norm(on.future.deviation())/std::max(1e-12,cv::norm(off.future.deviation()));
    std::cout << scenario.name << " seed=" << seed << " current_std_mm=" << cv::norm(off.current.deviation())*1000
              << " -> " << cv::norm(on.current.deviation())*1000 << " future_std_mm=" << cv::norm(off.future.deviation())*1000
              << " -> " << cv::norm(on.future.deviation())*1000 << " static_fraction=" << double(on.stationary_samples)/on.current.n
              << " release_s=" << on.release_delay << " false_static=" << on.false_static << '/' << on.motion_samples << '\n';
    if (scenario.position_sigma==0 && (on.current.rmse()>1e-10 || on.future.rmse()>1e-10))
        throw std::runtime_error("Zero-motion update introduced error with exact observations");
    if (!scenario.stop_move_stop && !scenario.slow_motion && !scenario.rotating && scenario.position_sigma <= 0.01) {
        if (!(current_ratio<0.8 && future_ratio<0.3 && on.stationary_samples>0.8*on.current.n && on.constraints>0))
            throw std::runtime_error("Stationary A/B did not improve: "+scenario.name+" seed="+std::to_string(seed));
    }
    if (scenario.stop_move_stop && (!std::isfinite(on.release_delay) || on.release_delay>0.55 ||
        !std::isfinite(on.reentry_delay) || on.reentry_delay>2 || on.false_static>0.20*on.motion_samples))
        throw std::runtime_error("Static-to-moving transition failed");
    if ((scenario.slow_motion || scenario.rotating) && on.constraints)
        throw std::runtime_error("Moving target incorrectly constrained: "+scenario.name);
}
}  // namespace

int main(int argc,char** argv) {
    try {
        bool test=false;
        int seeds=10;
        unsigned first_seed=100;
        std::filesystem::path output="experiments/results/stationary_ab";
        for (int i=1;i<argc;++i) {
            const std::string option=argv[i];
            if (option=="--test") { test=true; seeds=2; first_seed=42; }
            else if (option=="--output" && i+1<argc) output=argv[++i];
            else if (option=="--seeds" && i+1<argc) seeds=std::stoi(argv[++i]);
            else if (option=="--first-seed" && i+1<argc) first_seed=std::stoul(argv[++i]);
            else throw std::invalid_argument("Usage: stationary_ab [--test] [--output DIR] [--seeds N] [--first-seed N]");
        }
        if (seeds<1 || seeds>1000) throw std::invalid_argument("Invalid seed count");
        const auto config=load_config(EKF_EXPERIMENT_CONFIG_PATH);
        std::vector<Scenario> scenarios{
            {"static_ideal",0,0}, {"static_position",0.01,0}, {"static_pose",0.01,0.03},
            {"static_two_plates",0.01,0.03,false,false,false,false,true},
            {"static_noisy",0.03,0.06}, {"static_irregular",0.01,0.03,false,false,false,true},
            {"stop_move_stop",0.01,0.03,true}, {"slow_translation",0.01,0.03,false,true},
            {"rotating_center_fixed",0.01,0.03,false,false,true}};
        std::ofstream summary,trace;
        if (!test) {
            std::filesystem::create_directories(output);
            summary.open(output/"summary.csv");
            trace.open(output/"trace.csv");
            if (!summary || !trace) throw std::runtime_error("Cannot create experiment CSV files");
            summary << std::setprecision(10)
                << "scenario,seed,variant,position_sigma_m,rotation_sigma_rad,samples,current_std_x_mm,current_std_y_mm,current_std_z_mm,current_std_3d_mm,bias_3d_mm,current_rmse_mm,future_std_x_mm,future_std_y_mm,future_std_z_mm,future_std_3d_mm,future_rmse_mm,stationary_fraction,first_entry_s,release_delay_s,reentry_delay_s,constraint_updates,moving_rmse_mm,false_static_fraction\n";
            trace << std::setprecision(10)
                << "scenario,seed,time,truth_x,truth_y,truth_z,obs_x,obs_y,obs_z,baseline_x,baseline_y,baseline_z,zupt_x,zupt_y,zupt_z,future_truth_x,future_truth_y,future_truth_z,baseline_future_x,baseline_future_y,baseline_future_z,zupt_future_x,zupt_future_y,zupt_future_z,baseline_vx,baseline_vy,baseline_vz,zupt_vx,zupt_vy,zupt_vz,stationary,true_moving,evaluate\n";
        }
        for (const auto& scenario : scenarios) {
            if (test && scenario.name=="static_noisy") continue;
            for (int i=0;i<seeds;++i) {
                const unsigned seed=first_seed+i;
                const auto metrics=run(config.tracker,scenario,seed,(!test && i==0) ? &trace : nullptr,test);
                if (!test) write_summary(summary,scenario,seed,metrics);
                verify(scenario,metrics,seed);
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "Stationary A/B error: " << e.what() << '\n';
        return 1;
    }
}
