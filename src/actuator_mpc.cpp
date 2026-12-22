#include "actuator_mpc.hpp"
#include <Eigen/Cholesky>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace ekf {
AxisDynamics actuator_dynamics(double gain,double tau,double h) {
    if(!std::isfinite(gain)||gain<=0||!std::isfinite(tau)||tau<=0||!std::isfinite(h)||h<0)
        throw std::invalid_argument("Invalid angle actuator model");
    const cv::Matx22d a(0,1,-gain/tau,-1/tau);
    const double trace=-.5/tau,d=trace*trace-gain/tau;
    double c,s;
    if(std::abs(d)<1e-10){c=std::exp(trace*h);s=h*c;}
    else if(d>0){const double root=std::sqrt(d),ep=std::exp((trace+root)*h),em=std::exp((trace-root)*h);c=.5*(ep+em);s=.5*(ep-em)/root;}
    else {const double root=std::sqrt(-d),decay=std::exp(trace*h);c=decay*std::cos(root*h);s=decay*std::sin(root*h)/root;}
    const auto e=cv::Matx22d::eye()*c+(a-cv::Matx22d::eye()*trace)*s;
    if(!cv::checkRange(cv::Mat(e)))throw std::invalid_argument("Non-finite angle actuator discretization");
    return {e,{1-e(0,0),-e(1,0)}};
}
ActuatorMpc::ActuatorMpc(GimbalConfig config,ActuatorConfig actuator):config_(config),actuator_(actuator) {
    GimbalMpc validate(config);
    if(!std::isfinite(actuator.input_delay_seconds)||actuator.input_delay_seconds<0||
       actuator.input_delay_seconds>=config.mpc.horizon*config.mpc.dt)
        throw std::invalid_argument("Actuator delay must be shorter than prediction horizon");
    for(int axis=0;axis<2;++axis)actuator_dynamics(actuator.angle_gain[axis],actuator.rate_time_constant[axis],config.mpc.dt);
}
void ActuatorMpc::reset(){queue_.clear();ready_=false;}
void ActuatorMpc::sent(std::uint64_t ns,cv::Vec2d angle) {
    for(double v:angle.val)if(!std::isfinite(v))throw std::invalid_argument("Invalid sent angle");
    const auto apply=ns+std::uint64_t(std::llround(actuator_.input_delay_seconds*1e9));
    if(!queue_.empty()&&apply<=queue_.back().apply_ns)throw std::invalid_argument("Non-increasing command time");
    queue_.push_back({apply,angle});last_command_=angle;
}
GimbalPlan ActuatorMpc::solve(std::uint64_t now,const GimbalState& feedback,std::span<const GimbalState> ref,double submission_delay_seconds) {
    const auto started=std::chrono::steady_clock::now();const int n=config_.mpc.horizon;
    if(int(ref.size())!=n)throw std::invalid_argument("Actuator reference horizon mismatch");
    for(int axis=0;axis<2;++axis) {
        if(!std::isfinite(feedback.angle[axis])||!std::isfinite(feedback.rate[axis]))throw std::invalid_argument("Non-finite actuator feedback");
        for(const auto& r:ref)if(!std::isfinite(r.angle[axis])||!std::isfinite(r.rate[axis]))throw std::invalid_argument("Non-finite aim reference");
    }
    if(!ready_){last_command_=feedback.angle;queue_.push_back({0,last_command_});ready_=true;}
    while(queue_.size()>1&&queue_[1].apply_ns<=now)queue_.pop_front();
    GimbalPlan plan;plan.converged=true;
    for(const auto& r:ref)plan.pitch_limited |=r.angle[1]<config_.min_pitch||r.angle[1]>config_.max_pitch;
    plan.reference.assign(ref.begin(),ref.end());plan.predicted.resize(n);
    const double dt=config_.mpc.dt,delay=actuator_.input_delay_seconds+submission_delay_seconds;
    if(!std::isfinite(submission_delay_seconds)||submission_delay_seconds<0||delay>=n*dt)throw std::invalid_argument("Invalid command submission delay");
    for(int axis=0;axis<2;++axis) {
        using Row=Eigen::RowVectorXd;
        Eigen::MatrixXd map=Eigen::MatrixXd::Zero(2,n),positions(n,n),rates(n,n);
        Eigen::Vector2d base(feedback.angle[axis],feedback.rate[axis]);
        Eigen::VectorXd pb(n),vb(n);
        std::vector<Row> constraints;std::vector<double> low,high;
        const double k=actuator_.angle_gain[axis],tau=actuator_.rate_time_constant[axis];
        const auto constrain=[&](Row row,double value,double lo,double hi,double scale) {
            if(row.norm()<1e-12){if(value<lo-1e-5||value>hi+1e-5)plan.recovering=true;return;}
            scale=std::max(scale,row.norm());
            constraints.push_back(row/scale);low.push_back((lo-value)/scale);high.push_back((hi-value)/scale);
        };
        const auto state_constraints=[&](const Row& input,double constant) {
            constrain(map.row(1),base[1],-config_.max_rate[axis],config_.max_rate[axis],config_.max_rate[axis]);
            if(axis==1 || std::isfinite(config_.min_yaw))constrain(map.row(0),base[0],config_.lower(axis),config_.upper(axis),1);
            const Row acceleration=(k*(input-map.row(0))-map.row(1))/tau;
            const double ab=(k*(constant-base[0])-base[1])/tau;
            constrain(acceleration,ab,-config_.max_acceleration[axis],config_.max_acceleration[axis],config_.max_acceleration[axis]);
        };
        for(int step=0;step<n;++step) {
            double time=step*dt,end=(step+1)*dt;
            while(time<end-1e-10) {
                Row input=Row::Zero(n);double constant=queue_.front().angle[axis];
                double next=std::min(end,time+dt/4);
                for(const auto& old:queue_) {
                    const double t=(static_cast<long double>(old.apply_ns)-now)*1e-9;
                    if(t<=time+1e-10)constant=old.angle[axis];else next=std::min(next,t);
                }
                int variable=-1;
                for(int j=0;j<n;++j){const double t=delay+j*dt;if(t<=time+1e-10)variable=j;else {next=std::min(next,t);break;}}
                if(variable>=0){input[variable]=1;constant=0;}
                state_constraints(input,constant);
                const auto d=actuator_dynamics(k,tau,next-time);
                Eigen::Matrix2d a;for(int r=0;r<2;++r)for(int c=0;c<2;++c)a(r,c)=d.a(r,c);
                const Eigen::Vector2d b(d.b[0],d.b[1]);map=a*map+b*input;base=a*base+b*constant;
                state_constraints(input,constant);time=next;
            }
            positions.row(step)=map.row(0);rates.row(step)=map.row(1);pb[step]=base[0];vb[step]=base[1];
            Row command=Row::Zero(n);command[step]=1;
            if(axis==1 || std::isfinite(config_.min_yaw))constrain(command,0,config_.lower(axis),config_.upper(axis),1);
            Row difference=command;if(step)difference[step-1]=-1;
            const double interval=step ? dt : config_.control_period();
            const double limit=config_.max_rate[axis]*interval;
            constrain(difference,step?0:-last_command_[axis],-limit,limit,limit);
        }
        Eigen::MatrixXd diff=Eigen::MatrixXd::Identity(n,n);for(int i=1;i<n;++i)diff(i,i-1)=-1;
        Eigen::VectorXd prior=Eigen::VectorXd::Zero(n);prior[0]=last_command_[axis];
        Eigen::VectorXd angle(n),rate(n);for(int i=0;i<n;++i){angle[i]=ref[i].angle[axis];rate[i]=ref[i].rate[axis];}
        // The first move starts one control period after the last command.
        // Scale its integrated squared slew penalty by the interval ratio.
        const double first_scale=std::sqrt(dt/config_.control_period());
        diff(0,0)*=first_scale;
        prior[0]*=first_scale;
        const double penalty=config_.mpc.acceleration_weight/(dt*dt);

        const Eigen::MatrixXd h=config_.mpc.position_weight*positions.transpose()*positions+
            config_.mpc.velocity_weight*rates.transpose()*rates+penalty*diff.transpose()*diff+Eigen::MatrixXd::Identity(n,n)*1e-8;
        const Eigen::VectorXd rhs=config_.mpc.position_weight*positions.transpose()*(angle-pb)+
            config_.mpc.velocity_weight*rates.transpose()*(rate-vb)+penalty*diff.transpose()*prior;
        Eigen::MatrixXd c(constraints.size(),n);Eigen::VectorXd lo(low.size()),hi(high.size());
        for(std::size_t i=0;i<constraints.size();++i){c.row(i)=constraints[i];lo[i]=low[i];hi[i]=high[i];}
        Eigen::VectorXd u=h.llt().solve(rhs);
        const Eigen::VectorXd free_projection=c*u;
        bool converged=(free_projection.array()>=lo.array()).all()&&(free_projection.array()<=hi.array()).all();
        double primal=0,dual_res=0;
        if(!converged) {
            // Infeasible-start primal-dual interior point method. Only the n x n
            // Schur complement is factored, even when there are many state bounds.
            const int m=2*c.rows();
            Eigen::MatrixXd g(m,n);g.topRows(c.rows())=c;g.bottomRows(c.rows())=-c;
            Eigen::VectorXd bound(m);bound.head(c.rows())=hi;bound.tail(c.rows())=-lo;
            Eigen::VectorXd slack=(bound-g*u).cwiseMax(1.),lambda=Eigen::VectorXd::Ones(m);
            const auto fraction=[](const Eigen::VectorXd& x,const Eigen::VectorXd& dx) {
                double alpha=1.;for(int i=0;i<x.size();++i)if(dx[i]<0)alpha=std::min(alpha,-x[i]/dx[i]);return alpha;
            };
            for(int iteration=1;iteration<=std::min(config_.mpc.max_iterations,100);++iteration) {
                const Eigen::VectorXd rp=g*u+slack-bound,rd=h*u-rhs+g.transpose()*lambda;
                const double mu=slack.dot(lambda)/m;
                primal=rp.lpNorm<Eigen::Infinity>();dual_res=rd.lpNorm<Eigen::Infinity>();
                plan.iterations=std::max(plan.iterations,iteration);
                if(primal<=config_.mpc.tolerance&&dual_res<=config_.mpc.tolerance&&mu<=config_.mpc.tolerance){converged=true;break;}
                if(!std::isfinite(mu)||mu>1e30)break;
                const Eigen::VectorXd ratio=lambda.cwiseQuotient(slack);
                Eigen::MatrixXd schur=h+g.transpose()*ratio.asDiagonal()*g;
                schur.diagonal().array()+=1e-10;
                Eigen::LLT<Eigen::MatrixXd> factor(schur);
                if(factor.info()!=Eigen::Success)break;
                const auto direction=[&](const Eigen::VectorXd& rc,Eigen::VectorXd& dx,Eigen::VectorXd& ds,Eigen::VectorXd& dl) {
                    dx=factor.solve(-rd+g.transpose()*(rc-lambda.cwiseProduct(rp)).cwiseQuotient(slack));
                    ds=-rp-g*dx;dl=(-rc-lambda.cwiseProduct(ds)).cwiseQuotient(slack);
                };
                Eigen::VectorXd dx,ds,dl;direction(slack.cwiseProduct(lambda),dx,ds,dl);
                const double ap=fraction(slack,ds),ad=fraction(lambda,dl);
                const double affine=(slack+ap*ds).dot(lambda+ad*dl)/m;
                const double sigma=std::pow(std::clamp(affine/mu,0.,1.),3);
                const Eigen::VectorXd rc=slack.cwiseProduct(lambda)+ds.cwiseProduct(dl)-Eigen::VectorXd::Constant(m,sigma*mu);
                direction(rc,dx,ds,dl);
                const double primal_step=.995*fraction(slack,ds),dual_step=.995*fraction(lambda,dl);
                u+=primal_step*dx;slack+=primal_step*ds;lambda+=dual_step*dl;
            }
            primal=std::max(0.,std::max((c*u-hi).maxCoeff(),(lo-c*u).maxCoeff()));
            dual_res=(h*u-rhs+g.transpose()*lambda).lpNorm<Eigen::Infinity>();
        }
        plan.converged &=converged;plan.primal_residual=std::max(plan.primal_residual,primal);plan.dual_residual=std::max(plan.dual_residual,dual_res);
        if(!converged||!u.allFinite()||primal>std::max(1e-4,config_.mpc.tolerance*10))throw std::invalid_argument("Actuator QP infeasible/unconverged: axis="+std::to_string(axis)+" primal="+std::to_string(primal)+" dual="+std::to_string(dual_res));
        const auto angles=positions*u+pb,velocities=rates*u+vb;
        plan.command_angle[axis]=std::clamp(u[0],config_.lower(axis),config_.upper(axis));
        for(int i=0;i<n;++i){plan.predicted[i].angle[axis]=angles[i];plan.predicted[i].rate[axis]=velocities[i];}
        plan.acceleration[axis]=(velocities[0]-feedback.rate[axis])/dt;
    }
    plan.solve_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();return plan;
}
} // namespace ekf
