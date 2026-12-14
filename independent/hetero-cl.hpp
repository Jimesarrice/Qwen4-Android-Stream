#pragma once
#include "gpu.hpp"
#include <chrono>
#include <cmath>
#include <algorithm>

class HeteroCL : protected GpuProjection {
    std::vector<cl_mem> allocated;
    std::vector<cl_kernel> kernels;
protected:
    using Timer = std::chrono::steady_clock;
    static double since(Timer::time_point t) { return std::chrono::duration<double>(Timer::now()-t).count(); }
    decltype(&clFlush) flushQueue;
    decltype(&clFinish) finishQueue;
    void compile(const char *src) {
        init(false);
        flushQueue = (decltype(flushQueue))dlsym(library,"clFlush");
        finishQueue = (decltype(finishQueue))dlsym(library,"clFinish");
        if (!flushQueue || !finishQueue) throw std::runtime_error("OpenCL queue functions");
        int e;
        program=clCreateProgramWithSource_(context,1,&src,nullptr,&e);
        ok(e);
        if(clBuildProgram_(program,1,&device,"",nullptr,nullptr)) {
            char log[8192]={};
            clGetProgramBuildInfo_(program,device,CL_PROGRAM_BUILD_LOG,sizeof(log),log,nullptr);
            throw std::runtime_error(std::string("CL compile: ")+log);
        }
    }
    cl_kernel make(const char *name) {
        int e;
        auto k=clCreateKernel_(program,name,&e); ok(e);
        kernels.push_back(k); return k;
    }
    cl_mem alloc(size_t bytes) {
        int e;
        auto b=clCreateBuffer_(context,CL_MEM_READ_WRITE,bytes,nullptr,&e); ok(e);
        allocated.push_back(b); return b;
    }
    void put(cl_mem b,size_t offset,size_t n,const void *p) {
        ok(clEnqueueWriteBuffer_(queue,b,CL_FALSE,offset,n,p,0,nullptr,nullptr));
    }
    void get(cl_mem b,size_t n,void *p) {
        ok(clEnqueueReadBuffer_(queue,b,CL_TRUE,0,n,p,0,nullptr,nullptr));
    }
    template<class... Args> void launch(cl_kernel k,size_t x,size_t y,size_t width,const Args&... args) {
        int i=0;
        (ok(clSetKernelArg_(k,i++,sizeof(args),&args)),...);
        size_t grid[]={x,y},block[]={width,1};
        ok(clEnqueueNDRangeKernel_(queue,k,2,nullptr,grid,block,0,nullptr,nullptr));
    }
    static void compare(const float *a,const float *b,size_t n,const char *kind) {
        double s=0,e=0,m=0;
        for(size_t i=0;i<n;i++) {
            double delta=double(a[i])-b[i];
            s+=double(b[i])*b[i]; e+=delta*delta; m=std::max(m,std::abs(delta));
        }
        double rel=sqrt(e/std::max(1.e-30,s));
        fprintf(stderr,"gpu_check kind=%s n=%zu rel_l2=%.8g max_abs=%.8g\n",kind,n,rel,m);
        if(!std::isfinite(rel)||rel>0.01) throw std::runtime_error("GPU check failed");
    }
    ~HeteroCL() {
        for(auto k:kernels) clReleaseKernel_(k);
        for(auto b:allocated) clReleaseMemObject_(b);
    }
};
