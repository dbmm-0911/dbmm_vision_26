#include "app_config.hpp"
#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <opencv2/calib3d.hpp>
#include <iostream>
#include <random>
#include <source_location>
using namespace ekf;
namespace {
void check(bool value,const char* message,std::source_location at=std::source_location::current()) {
    if(!value)throw std::runtime_error(std::string(message)+" at "+std::to_string(at.line()));
}
cv::Matx33d cvmatrix(const Eigen::Matrix3d& m) {
    cv::Matx33d r;for(int i=0;i<3;++i)for(int j=0;j<3;++j)r(i,j)=m(i,j);return r;
}
// Independent oracle: Eigen axis-angle composition, no tracker/model calls.
PredictedPlate oracle(const TrackerConfig& c,const RobotState& x,int reference,int slot) {
    const auto& s=c.slots[slot];
    Eigen::Matrix3d body=(Eigen::AngleAxisd(x[15],Eigen::Vector3d::UnitY())*
                         Eigen::AngleAxisd(x[16],Eigen::Vector3d::UnitX())*
                         Eigen::AngleAxisd(x[9],Eigen::Vector3d::UnitZ())).toRotationMatrix();
    const double radius=x[12]+s.group*x[13];
    Eigen::Vector3d point=Eigen::Vector3d(x.data())+body*Eigen::Vector3d(radius*std::cos(s.azimuth),radius*std::sin(s.azimuth),(s.group-reference)*x[14]);
    Eigen::Vector3d normal(std::cos(s.mount_pitch)*std::cos(s.azimuth),std::cos(s.mount_pitch)*std::sin(s.azimuth),std::sin(s.mount_pitch));
    Eigen::Vector3d right(-std::sin(s.azimuth),std::cos(s.azimuth),0),down=right.cross(normal);
    Eigen::Matrix3d mount;mount.col(0)=right;mount.col(1)=down;mount.col(2)=-normal;
    return {{point[0],point[1],point[2]},cvmatrix(body*mount),{}};
}
RobotState advance(RobotState x,double t) {
    for(int i=0;i<3;++i){x[i]+=t*x[i+3]+.5*t*t*x[i+6];x[i+3]+=t*x[i+6];}
    x[9]=wrap_angle(x[9]+t*x[10]+.5*t*t*x[11]);x[10]+=t*x[11];return x;
}
// Numerical quadrature of exp(A*s) G Qc G' exp(A*s)' for the continuous SDE.
RobotCovariance independent_q(const TrackerConfig& c,double t) {
    RobotCovariance q=RobotCovariance::Zero();constexpr int count=400;
    for(int k=0;k<count;++k){double s=(k+.5)*t/count;Eigen::Vector3d v(.5*s*s,s,1);
        for(int a=0;a<4;++a){int indices[3]={a,a+3,a+6};double density=c.translation_jerk_density[a%3];if(a==3){indices[0]=9;indices[1]=10;indices[2]=11;density=c.yaw_jerk_density;}
            for(int i=0;i<3;++i)for(int j=0;j<3;++j)q(indices[i],indices[j])+=density*v[i]*v[j]*t/count;}}
    q(15,15)=c.tilt_noise_density[0]*t;q(16,16)=c.tilt_noise_density[1]*t;return q;
}
}
int main(int argc,char**argv) {
    check(argc==2,"config required");auto config=load_config(argv[1]).tracker;
    RobotState x=RobotState::Zero();x.head<3>()<<4,.2,.1;x.segment<3>(3)<<.4,-.2,.1;x.segment<3>(6)<<.2,.1,-.05;x[10]=1.2;x[11]=-.3;x[12]=.21;x[13]=.016;x[14]=.014;
    double worst=0;
    for(double yaw:{-3.1415926,-1.,.4,3.1415926})for(double p:{-.3,.0,.25})for(double roll:{-.2,.17})for(int group:{0,1})for(int slot=0;slot<4;++slot) {
        x[9]=yaw;x[15]=p;x[16]=roll;auto a=robot_plate_model(config,x,group,slot);auto b=oracle(config,x,group,slot);
        check(cv::norm(a.center-b.center)<1e-12&&cv::norm(cv::Mat(a.rotation-b.rotation))<1e-12,"independent observation model mismatch");
        constexpr double eps=1e-6;
        for(int column=0;column<kStateSize;++column){RobotState hi=x,lo=x;hi[column]+=eps;lo[column]-=eps;auto plus=oracle(config,hi,group,slot),minus=oracle(config,lo,group,slot);auto dp=(plus.center-minus.center)/(2*eps);auto dr=(plus.rotation-minus.rotation)*a.rotation.t()*(1/(2*eps));
            Eigen::Matrix<double,6,1> numerical;for(int row=0;row<3;++row)numerical[row]=dp[row];numerical[3]=(dr(2,1)-dr(1,2))*.5;numerical[4]=(dr(0,2)-dr(2,0))*.5;numerical[5]=(dr(1,0)-dr(0,1))*.5;
            worst=std::max(worst,(numerical-a.jacobian.col(column)).cwiseAbs().maxCoeff());}
    }
    check(worst<1e-7,"observation Jacobian finite difference failed");std::cout<<"observation_jacobian_max_abs_error="<<worst<<'\n';
    for(double t:{0.,.001,.016,.05,.2}) {
        auto f=robot_transition(t);auto expected=advance(x,t),actual=RobotState(f*x);actual[9]=wrap_angle(actual[9]);check((expected-actual).norm()<1e-12,"constant acceleration propagation");
        auto q=robot_process_noise(config,t),numeric=independent_q(config,t);check((q-numeric).norm()<1e-6,"continuous process-noise integration");
        Eigen::SelfAdjointEigenSolver<RobotCovariance> e(q);check(e.eigenvalues().minCoeff()>-1e-12,"non-PSD Q");
        auto f2=robot_transition(.031);check((robot_process_noise(config,t+.031)-f2*q*f2.transpose()-robot_process_noise(config,.031)).norm()<1e-12,"Q time splitting failed");
    }
    bool rejected=false;try{robot_transition(-.1);}catch(const std::invalid_argument&){rejected=true;}check(rejected,"negative dt accepted");
    // Preserve the full pose covariance, including cross terms, in R.
    {
        auto c=config;c.initial_slot=0;auto pose=oracle(c,x,0,0);RobotTracker filter(c);
        check(bool(filter.initialize({{pose.center,std::nullopt,1.,pose.rotation}})),"full R initialization");
        cv::Matx<double,6,6> r=cv::Matx<double,6,6>::eye()*.01;r(0,4)=r(4,0)=.002;
        PlateMeasurement m{pose.center,std::nullopt,1.,pose.rotation,std::nullopt,r};
        auto joint=filter.joint_observation({m},filter.plates(),{{0,0}});
        check(std::abs(joint.noise(0,4)-.002)<1e-12,"pose cross covariance discarded");
        check(std::abs(joint.noise(4,0)-.002)<1e-12,"pose cross covariance asymmetry");
    }
    // Position + yaw is a genuine 4D observation, not merely an association gate.
    {
        auto c=config;c.initial_slot=0;auto pose=oracle(c,x,0,0);RobotTracker filter(c);
        check(bool(filter.initialize({{pose.center,std::nullopt,1.,pose.rotation}})),"yaw-only initialization");
        auto prediction=filter.plates();auto n=prediction[0].outward_normal();double yaw=std::atan2(n[1],n[0]);
        std::vector<PlateMeasurement> observations{{prediction[0].center,wrap_angle(yaw+.1),1.,std::nullopt}};
        auto joint=filter.joint_observation(observations,prediction,{{0,0}});
        check(joint.innovation.size()==4&&std::abs(joint.innovation[3]-.1)<1e-12,"yaw-only observation discarded");
        auto before=*filter.snapshot();constexpr double eps=1e-6;
        for(int col=0;col<17;++col){auto hi=before.state,lo=before.state;hi[col]+=eps;lo[col]-=eps;auto plus=oracle(c,hi,0,0).outward_normal(),minus=oracle(c,lo,0,0).outward_normal();double numerical=wrap_angle(std::atan2(plus[1],plus[0])-std::atan2(minus[1],minus[0]))/(2*eps);check(std::abs(numerical-joint.jacobian(3,col))<1e-7,"yaw-only Jacobian");}
        check(filter.update(joint),"yaw-only update rejected");n=filter.plates()[0].outward_normal();check(std::abs(wrap_angle(yaw+.1-std::atan2(n[1],n[0])))<.1,"yaw-only update ineffective");
    }
    // A one-plate motion residual must not be absorbed into static geometry.
    {
        auto c=config;c.initial_slot=0;auto pose=oracle(c,x,0,0);RobotTracker filter(c);
        check(bool(filter.initialize({{pose.center,std::nullopt,1.,pose.rotation}})),"geometry initialization");
        auto before=*filter.snapshot();auto plate=filter.plates()[0];
        std::vector<PlateMeasurement> one{{plate.center+cv::Vec3d(.03,.01,0),std::nullopt,1.,plate.rotation}};
        auto joint=filter.joint_observation(one,filter.plates(),{{0,0}});check(!joint.geometry_observable,"single plate marked geometrically observable");check(filter.update(joint),"single-plate nuisance update rejected");auto after=*filter.snapshot();
        check((after.state.segment<3>(12)-before.state.segment<3>(12)).norm()<1e-12,"single plate changed geometry");
        check((after.covariance.block<3,3>(12,12)-before.covariance.block<3,3>(12,12)).norm()<1e-12,"frozen geometry became overconfident");
        auto pred=filter.plates();std::vector<PlateMeasurement> two{{pred[0].center,std::nullopt,1.,pred[0].rotation},{pred[1].center,std::nullopt,1.,pred[1].rotation}};
        check(filter.joint_observation(two,pred,{{0,0},{1,1}}).geometry_observable,"adjacent full poses should expose geometry");
    }
    // Estimated tilt-rate diagnostics must not silently alter the EKF mean.
    {
        auto c=config;c.initial_slot=0;RobotState seed_state=x;seed_state[15]=0;seed_state[16]=0;
        auto seed=oracle(c,seed_state,0,0);RobotTracker filter(c);
        check(bool(filter.initialize({{seed.center,std::nullopt,1.,seed.rotation}})),"tilt initialization");
        filter.predict(.1);seed_state[15]=.12;seed_state[16]=-.08;auto tilted=oracle(c,seed_state,0,0);
        std::vector<PlateMeasurement> measurement{{tilted.center,std::nullopt,1.,tilted.rotation}};
        check(filter.update(filter.joint_observation(measurement,filter.plates(),{{0,0}})),"tilt update");
        auto before=*filter.snapshot();check(cv::norm(before.tilt_rate)>1e-4,"diagnostic tilt-rate fixture ineffective");
        auto after=filter.predictAt(1'000'000'000,1'200'000'000);
        check(std::abs(after.state[15]-before.state[15])<1e-12&&std::abs(after.state[16]-before.state[16])<1e-12,"unmodelled tilt-rate input remains");
        auto f=robot_transition(.2);
        check((after.covariance-f*before.covariance*f.transpose()-robot_process_noise(c,.2)).norm()<1e-12,"mean/covariance transition mismatch");
    }
    config.initial_slot=0;config.measurement_stddev={.005,.005,.005,.03};config.orientation_stddev={.03,.03,.03};
    std::mt19937 generator(20261216);std::normal_distribution<double> normal;
    auto gaussian=[&] {return normal(generator);};
    const double dt=.02;auto q=independent_q(config,dt);Eigen::SelfAdjointEigenSolver<RobotCovariance> eig(q);RobotCovariance root=eig.eigenvectors()*eig.eigenvalues().cwiseMax(0).cwiseSqrt().asDiagonal();
    double nis=0,nees=0;int samples=0,accepted=0;
    for(int run=0;run<40;++run) {
        RobotState truth=RobotState::Zero();truth.head<3>()<<4,.2,.1;truth[9]=.4;truth[15]=.08;truth[16]=-.06;
        for(int i=0;i<3;++i){truth[3+i]=config.velocity_stddev[i]*gaussian();truth[6+i]=config.acceleration_stddev[i]*gaussian();truth[12+i]=config.geometry_mean[i]+config.geometry_stddev[i]*gaussian();}
        truth[10]=config.yaw_rate_stddev[0]*gaussian();truth[11]=config.yaw_rate_stddev[1]*gaussian();RobotTracker tracker(config);
        for(int tick=0;tick<200;++tick) {
            if(tick){truth=advance(truth,dt);RobotState w;for(auto& v:w)v=gaussian();truth+=root*w;truth[9]=wrap_angle(truth[9]);tracker.predict(dt);}
            std::vector<PlateMeasurement> observations;
            for(int slot=0;slot<4;++slot){auto plate=oracle(config,truth,0,slot);cv::Vec3d center=plate.center;for(int i=0;i<3;++i)center[i]+=.005*gaussian();cv::Vec3d error(.03*gaussian(),.03*gaussian(),.03*gaussian());cv::Matx33d rotation;cv::Rodrigues(error,rotation);observations.push_back({center,std::nullopt,1.,rotation*plate.rotation});}
            std::vector<PlateMatch> matches;
            if(!tracker.initialized()){check(bool(tracker.initialize({observations[0]})),"initialization failed");for(int s=1;s<4;++s)matches.push_back({std::size_t(s),std::size_t(s)});}else for(int s=0;s<4;++s)matches.push_back({std::size_t(s),std::size_t(s)});
            auto joint=tracker.joint_observation(observations,tracker.plates(),matches);double n=mahalanobis_squared(joint.innovation,joint.covariance);check(tracker.update(joint),"oracle update rejected");++accepted;
            auto snap=*tracker.snapshot();Eigen::SelfAdjointEigenSolver<RobotCovariance> e(snap.covariance);check(e.eigenvalues().minCoeff()>-1e-12,"non-PSD posterior");
            if(tick>=40){RobotState error=snap.state-truth;for(int axis:{9,15,16})error[axis]=wrap_angle(error[axis]);nis+=n;nees+=mahalanobis_squared(error,snap.covariance);++samples;}
        }
    }
    std::cout<<"monte_carlo_runs=40 samples="<<samples<<" accepted="<<accepted<<" mean_NIS="<<nis/samples<<" expected_NIS=24 mean_NEES="<<nees/samples<<" expected_NEES=17\n";
    check(nis/samples>20.4&&nis/samples<27.6,"NIS inconsistent");check(nees/samples>12.75&&nees/samples<21.25,"NEES inconsistent");
}
