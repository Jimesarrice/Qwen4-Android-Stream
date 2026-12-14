#pragma once
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <dlfcn.h>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#include <cstdio>
#include <chrono>

class GpuProjection {
  protected:
    void *library = nullptr;
    cl_device_id device = nullptr;
    cl_context context = nullptr;
    cl_command_queue queue = nullptr;
    cl_program program = nullptr;
    cl_kernel kernel = nullptr;
    cl_mem input = nullptr, output = nullptr;
    std::map<const void *, cl_mem> buffers;
    uint64_t calls = 0, weight_bytes = 0;
    double pack_s = 0, weight_upload_s = 0, input_write_s = 0, launch_s = 0, readback_s = 0;
#define CL_FN(f) decltype(&f) f##_ = nullptr;
    CL_FN(clGetPlatformIDs)
    CL_FN(clGetDeviceIDs) CL_FN(clCreateContext) CL_FN(clCreateCommandQueue) CL_FN(clCreateProgramWithSource)
        CL_FN(clBuildProgram) CL_FN(clGetProgramBuildInfo) CL_FN(clCreateKernel) CL_FN(clCreateBuffer)
            CL_FN(clSetKernelArg) CL_FN(clEnqueueWriteBuffer) CL_FN(clEnqueueNDRangeKernel)
                CL_FN(clEnqueueReadBuffer) CL_FN(clReleaseMemObject) CL_FN(clReleaseKernel)
                    CL_FN(clReleaseProgram) CL_FN(clReleaseCommandQueue) CL_FN(clReleaseContext)
#undef CL_FN
                        static void ok(int rc) {
        if (rc)
            throw std::runtime_error("OpenCL error " + std::to_string(rc));
    }

  public:
    void init(bool head=true) {
        library = dlopen("libOpenCL.so", RTLD_NOW | RTLD_LOCAL);
        if (!library)
            throw std::runtime_error(dlerror());
#define LOAD(f)                                                                                              \
    f##_ = (decltype(f##_))dlsym(library, #f);                                                               \
    if (!f##_)                                                                                               \
        throw std::runtime_error(#f);
        LOAD(clGetPlatformIDs)
        LOAD(clGetDeviceIDs) LOAD(clCreateContext) LOAD(clCreateCommandQueue) LOAD(clCreateProgramWithSource)
            LOAD(clBuildProgram) LOAD(clGetProgramBuildInfo) LOAD(clCreateKernel) LOAD(clCreateBuffer)
                LOAD(clSetKernelArg) LOAD(clEnqueueWriteBuffer) LOAD(clEnqueueNDRangeKernel)
                    LOAD(clEnqueueReadBuffer) LOAD(clReleaseMemObject) LOAD(clReleaseKernel)
                        LOAD(clReleaseProgram) LOAD(clReleaseCommandQueue) LOAD(clReleaseContext)
#undef LOAD
                            cl_platform_id platform;
        cl_int e;
        ok(clGetPlatformIDs_(1, &platform, nullptr));
        ok(clGetDeviceIDs_(platform, CL_DEVICE_TYPE_GPU, 1, &device, nullptr));
        context = clCreateContext_(nullptr, 1, &device, nullptr, nullptr, &e);
        ok(e);
        queue = clCreateCommandQueue_(context, device, 0, &e);
        ok(e);
        if (!head) return;
        const char *src = R"CLC(
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
__kernel void integer_head(__global const uchar *w,__global const uchar *input,
                           __global float *y,int cols,int rows,__local float *partial) {
    int lane=get_local_id(0), row=get_group_id(1)*64+get_local_id(1);
    __global const char *x=(__global const char *)input;
    __global const float *scales=(__global const float *)(input+cols);
    float total=0;
    for(int b=lane;b<cols/32;b+=4) {
        // One 16-bit word plane per 64 output rows, transposed once at upload.
        __global const ushort *p=(__global const ushort*)w+
            ((size_t)get_group_id(1)*(cols/32)+b)*576+get_local_id(1);
        float d=convert_float(as_half(*p))*scales[b];
        int acc=0;
        for(int j=0;j<8;++j) {
            ushort q=p[(j+1)*64];
            char2 low=vload2(0,x+32*b+2*j);
            char2 high=vload2(0,x+32*b+16+2*j);
            acc+=((int)(q&15)-8)*low.x+((int)((q>>8)&15)-8)*low.y;
            acc+=((int)((q>>4)&15)-8)*high.x+((int)(q>>12)-8)*high.y;
        }
        total+=d*acc;
    }
    int at=get_local_id(1)*4+lane;
    partial[at]=total;
    barrier(CLK_LOCAL_MEM_FENCE);
    if(!lane) y[row]=partial[at]+partial[at+1]+partial[at+2]+partial[at+3];
}
)CLC";
        program = clCreateProgramWithSource_(context, 1, &src, nullptr, &e);
        ok(e);
        if (clBuildProgram_(program, 1, &device, "-cl-fast-relaxed-math", nullptr, nullptr)) {
            char msg[4096] = {};
            clGetProgramBuildInfo_(program, device, CL_PROGRAM_BUILD_LOG, sizeof msg, msg, nullptr);
            throw std::runtime_error(msg);
        }
        kernel = clCreateKernel_(program, "integer_head", &e);
        ok(e);
        input = clCreateBuffer_(context, CL_MEM_READ_ONLY, 10240 * sizeof(float), nullptr, &e);
        ok(e);
        output = clCreateBuffer_(context, CL_MEM_WRITE_ONLY, 248320 * sizeof(float), nullptr, &e);
        ok(e);
    }
    ~GpuProjection() {
        if (calls)
            fprintf(stderr, "gpu_projection calls=%llu weights_bytes=%llu pack_s=%.6f weight_upload_s=%.6f input_write_s=%.6f launch_s=%.6f readback_s=%.6f\n",
                    (unsigned long long)calls, (unsigned long long)weight_bytes, pack_s,
                    weight_upload_s, input_write_s, launch_s, readback_s);
        for (auto &b : buffers)
            clReleaseMemObject_(b.second);
        if (input)
            clReleaseMemObject_(input);
        if (output)
            clReleaseMemObject_(output);
        if (kernel)
            clReleaseKernel_(kernel);
        if (program)
            clReleaseProgram_(program);
        if (queue)
            clReleaseCommandQueue_(queue);
        if (context)
            clReleaseContext_(context);
        if (library)
            dlclose(library);
    }
    std::vector<float> run(const uint8_t *data, int cols, int rows, const void *x, size_t xbytes) {
        if (cols > 10240 || cols % 32 || rows > 248320 || rows % 8)
            throw std::runtime_error("GPU matrix size");
        auto it = buffers.find(data);
        if (it == buffers.end()) {
            auto pack_start = std::chrono::steady_clock::now();
            int rc;
            size_t bytes = size_t(rows) * (cols / 32) * 18;
            void *source = (void *)data;
            std::vector<uint16_t> tiles;
            {
                if (rows % 64)
                    throw std::runtime_error("GPU tile dimensions");
                tiles.resize(bytes / 2);
#pragma omp parallel for schedule(static)
                for (int r = 0; r < rows; r += 64) {
                    for (int b = 0; b < cols / 32; ++b) {
                        uint16_t *dst = tiles.data() + (size_t(r / 64) * (cols / 32) + b) * 576;
                        for (int i = 0; i < 64; ++i) {
                            const uint8_t *block = data + (size_t(r + i) * (cols / 32) + b) * 18;
                            for (int j = 0; j < 9; ++j)
                                memcpy(dst + 64 * j + i, block + 2 * j, 2);
                        }
                    }
                }
                source = tiles.data();
            }
            pack_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - pack_start).count();
            auto upload_start = std::chrono::steady_clock::now();
            auto b = clCreateBuffer_(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, bytes, source, &rc);
            ok(rc);
            it = buffers.emplace(data, b).first;
            weight_upload_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - upload_start).count();
            weight_bytes += bytes;
        }
        auto input_start = std::chrono::steady_clock::now();
        ok(clEnqueueWriteBuffer_(queue, input, CL_FALSE, 0, xbytes, x, 0, nullptr, nullptr));
        input_write_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - input_start).count();
        ok(clSetKernelArg_(kernel, 0, sizeof(cl_mem), &it->second));
        ok(clSetKernelArg_(kernel, 1, sizeof(cl_mem), &input));
        ok(clSetKernelArg_(kernel, 2, sizeof(cl_mem), &output));
        ok(clSetKernelArg_(kernel, 3, sizeof(int), &cols));
        ok(clSetKernelArg_(kernel, 4, sizeof(int), &rows));
        ok(clSetKernelArg_(kernel, 5, 256 * 4, nullptr));
        size_t width = 4;
        size_t global[] = {width, (size_t)rows}, local[] = {width, 64};
        auto launch_start = std::chrono::steady_clock::now();
        ok(clEnqueueNDRangeKernel_(queue, kernel, 2, nullptr, global, local, 0, nullptr, nullptr));
        launch_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - launch_start).count();
        std::vector<float> result(rows);
        auto read_start = std::chrono::steady_clock::now();
        ok(clEnqueueReadBuffer_(queue, output, CL_TRUE, 0, rows * 4, result.data(), 0, nullptr, nullptr));
        readback_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - read_start).count();
        ++calls;
        return result;
    }
};
inline GpuProjection *gpu_projection = nullptr;
inline bool gpu_dense = false;
