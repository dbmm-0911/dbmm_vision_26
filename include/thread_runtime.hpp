#pragma once
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <pthread.h>
#include <sched.h>

namespace imca {
// 显式选择才修改调度；失败记录后继续使用系统默认调度。
inline void configure_thread(const char* role) {
    const std::string prefix=std::string("EKF_")+role;
    auto integer=[](const char* text,int low,int high) {
        char* end=nullptr; errno=0;
        const long value=std::strtol(text,&end,10);
        if(errno || end==text || *end || value<low || value>high) return -1;
        return static_cast<int>(value);
    };
    if(const auto* text=std::getenv((prefix+"_CPU").c_str())) {
        const int cpu=integer(text,0,CPU_SETSIZE-1);
        int error=EINVAL;
        if(cpu>=0) {
            cpu_set_t mask; CPU_ZERO(&mask); CPU_SET(cpu,&mask);
            error=pthread_setaffinity_np(pthread_self(),sizeof(mask),&mask);
        }
        if(error) std::cerr<<prefix<<" CPU affinity: "<<std::strerror(error)<<'\n';
    }
    if(const auto* text=std::getenv((prefix+"_FIFO_PRIORITY").c_str())) {
        const int priority=integer(text,sched_get_priority_min(SCHED_FIFO),sched_get_priority_max(SCHED_FIFO));
        sched_param params{}; params.sched_priority=priority;
        const int error=priority<0 ? EINVAL : pthread_setschedparam(pthread_self(),SCHED_FIFO,&params);
        if(error) std::cerr<<prefix<<" FIFO priority: "<<std::strerror(error)<<'\n';
    }
}
}
