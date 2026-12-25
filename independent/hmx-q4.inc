// Shared QKV + gate projection for Qwen4 GDN prefill, always K=2048.
// Each stripe holds 256 output channels. Only two expanded stripes live in VTCM.
#include "worker_pool.h"
#include "HAP_perf.h"
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>
extern worker_pool_context_t qstream_hmx_workers(remote_handle64 h);

enum { QK=2048, QN=12288, QSTRIPE=256, QWORK=8, QB=640, QWT=QK*32*2 };
typedef struct {
    const HVX_Vector *src;
    HVX_Vector *dst;
    worker_synctoken_t *done;
} QExpand;

static void expand_q4(void *arg) {
    QExpand *job = arg;
    const HVX_Vector *src = job->src;
    HVX_Vector *dst = job->dst;
    const HVX_Vector mask = Q6_V_vsplat_R(0x000f000f);
    const HVX_Vector bias = Q6_V_vsplat_R(0x00080008);
    for (int b=0; b<QK/32; ++b,src+=5,dst+=16) {
        const HVX_Vector scale=src[0];
        for (int i=0;i<4;++i) {
            HVX_Vector v=src[1+i];
            #pragma clang loop unroll(full)
            for (int j=0;j<4;++j) {
                HVX_Vector u = Q6_Vhf_equals_Vh(Q6_Vh_vsub_VhVh(Q6_V_vand_VV(v,mask),bias));
                dst[4*i+j]=Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(u,scale));
                v=Q6_Vuh_vlsr_VuhR(v,4);
            }
        }
    }
    worker_pool_synctoken_jobdone(job->done);
}

static void start_expand(worker_pool_context_t pool, QExpand *jobs, worker_synctoken_t *done,
                         const unsigned char *packed, unsigned char *bank) {
    worker_pool_synctoken_init(done,QWORK);
    for (int i=0;i<QWORK;++i) {
        jobs[i]=(QExpand){(const HVX_Vector *)(packed + i*(QK/32)*QB),
                          (HVX_Vector *)(bank+i*QWT),done};
        if (worker_pool_submit(pool,(worker_pool_job_t){expand_q4,jobs+i}))
            expand_q4(jobs+i);
    }
}

int qstream_hmx_q4(remote_handle64 h, const unsigned char *weights, int nw,
                   const unsigned char *input, int nx, int rows, unsigned char *output, int ny,
                   int64 *timings, int nt) {
    if (rows<=0 || rows>1024 || rows%32 || nw!=QN/32*(QK/32)*QB ||
        nx!=rows*QK*2 || ny!=rows*QN*2 || nt!=3 || !timings ||
        !weights || !input || !output || (((uintptr_t)weights|(uintptr_t)output)&127)) return 22;
    HmxMemory *memory=qstream_hmx_memory(h);
    const int bank_size=QSTRIPE*QK*2;
    int rc=reserve(memory,(void *)(uintptr_t)h,nx+2*bank_size+8192);
    if (rc) return rc;
    compute_res_hmx_mutex_t mutex={0};
    int modern = HAP_compute_res_hmx_lock(memory->id)!=0;
    if (modern && (rc=HAP_compute_res_hmx_lock3(memory->id,HAP_COMPUTE_RES_HMX_NON_SHARED,&mutex,100000)))
        return rc;
    const uint64_t begin=HAP_perf_get_time_us();
    unsigned char *a=memory->base;
    unsigned char *banks[2]={a+nx,a+nx+bank_size};
    unsigned char *tile=banks[1]+bank_size;
    __fp16 *scale=(__fp16 *)(tile+2048);
    for(int j=0;j<128;++j) scale[j]=(j<64 && j%2==0)?1.f:0.f;
    if ((uintptr_t)input&127) memcpy(a,input,nx);
    else for (int v=0;v<nx/128;++v) ((HVX_Vector*)a)[v]=((const HVX_Vector*)input)[v];
    worker_pool_context_t pool=qstream_hmx_workers(h);
    QExpand jobs[QWORK];
    worker_synctoken_t done;
    uint64_t wait=0, compute=0;
    start_expand(pool,jobs,&done,weights,banks[0]);
    for (int s=0;s<QN/QSTRIPE;++s) {
        const uint64_t t=HAP_perf_get_time_us();
        worker_pool_synctoken_wait(&done);
        wait+=HAP_perf_get_time_us()-t;
        if (s+1<QN/QSTRIPE)
            start_expand(pool,jobs,&done,weights+(s+1)*QWORK*(QK/32)*QB,banks[(s+1)&1]);
        const uint64_t t0=HAP_perf_get_time_us();
        if (modern) mutex.lock(mutex.mutex);
        for (int i=0;i<QWORK;++i) {
            const unsigned char *w=banks[s&1]+i*QWT;
            for (int r=0;r<rows/32;++r) {
                Q6_mxclracc_hf();
                Q6_bias_mxmem2_A(scale);
                for (int off=0;off<QWT;off+=65536) {
                    asm volatile("{ activation.hf = mxmem(%0,%2):deep\n weight.hf = mxmem(%1,%2) }"
                        ::"r"(a+r*QWT+off),"r"(w+off),"r"(65535):"memory");
                }
                asm volatile("mxmem(%0,%1):after.hf = acc" ::"r"(tile),"r"(0):"memory");
                HVX_Vector *dst=(HVX_Vector *)(output+((s*QWORK+i)*(rows/32)+r)*2048);
                #pragma clang loop unroll(full)
                for(int v=0;v<16;++v) dst[v]=((HVX_Vector *)tile)[v];
            }
        }
        if (modern) mutex.unlock(mutex.mutex);
        compute+=HAP_perf_get_time_us()-t0;
    }
    timings[0]=HAP_perf_get_time_us()-begin;
    timings[1]=wait;
    timings[2]=compute;
    if (modern) HAP_compute_res_hmx_unlock3(memory->id,HAP_COMPUTE_RES_HMX_NON_SHARED,&mutex);
    else HAP_compute_res_hmx_unlock(memory->id);
    return 0;
}
