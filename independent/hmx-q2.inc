#include "shape.h"
#include <math.h>

typedef struct {
    const HVX_Vector *panel;
    HVX_Vector *dst;
    int blocks;
    worker_synctoken_t *barrier;
} Q2Task;

static inline HVX_Vector dup_product(HVX_Vector factor, HVX_Vector scale) {
    HVX_Vector f=Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(factor),scale);
    return Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(f,f));
}

static void expand_q2(void *opaque) {
    Q2Task *task=opaque;
    const HVX_Vector *p=task->panel;
    HVX_Vector *out=task->dst;
    const HVX_Vector nib=Q6_V_vsplat_R(15),mask=Q6_V_vsplat_R(0x00030003);
    for (int b=0;b<task->blocks;++b,p+=PANEL_BYTES/128) {
        for (int t=0;t<4;++t) {
            HVX_VectorPair h=Q6_Wuh_vunpack_Vub(p[16+t]);
            HVX_VectorPair l=Q6_Wuw_vunpack_Vuh(Q6_V_lo_W(h));
            HVX_VectorPair u=Q6_Wuw_vunpack_Vuh(Q6_V_hi_W(h));
            HVX_Vector f[4]={Q6_V_lo_W(l),Q6_V_hi_W(l),Q6_V_lo_W(u),Q6_V_hi_W(u)};
            for (int g=0;g<4;++g) {
                HVX_Vector scale=dup_product(Q6_V_vand_VV(f[g],nib),p[20]);
                HVX_Vector min=dup_product(Q6_Vuw_vlsr_VuwR(f[g],4),p[21]);
                // Raw bytes hold columns [0,1,2,3] with four 2-bit planes.
                // Each HMX weight vector pairs adjacent K for 32 outputs.
                HVX_Vector raw=p[t*4+g];
                HVX_Vector a=Q6_V_vor_VV(Q6_V_vand_VV(raw,Q6_V_vsplat_R(255)),
                        Q6_V_vand_VV(Q6_Vw_vasl_VwR(raw,8),Q6_V_vsplat_R(0x00ff0000)));
                HVX_Vector z=Q6_V_vor_VV(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(raw,16),Q6_V_vsplat_R(255)),
                        Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(raw,8),Q6_V_vsplat_R(0x00ff0000)));
                #pragma clang loop unroll(full)
                for (int j=0;j<4;++j) {
                    HVX_Vector x=Q6_Vhf_equals_Vh(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(a,2*j),mask));
                    HVX_Vector y=Q6_Vhf_equals_Vh(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(z,2*j),mask));
                    *out++=Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(x,scale),min));
                    *out++=Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(y,scale),min));
                }
            }
        }
    }
    worker_pool_synctoken_jobdone(task->barrier);
}

static void expand_stripe(worker_pool_context_t pool, Q2Task *jobs,worker_synctoken_t *barrier,
                          const unsigned char *weights,unsigned char *bank,int k) {
    worker_pool_synctoken_init(barrier,8);
    for(int i=0;i<8;++i) {
        jobs[i]=(Q2Task){(const HVX_Vector *)(weights+i*(k/256)*PANEL_BYTES),
                         (HVX_Vector *)(bank+i*k*64),k/256,barrier};
        if(worker_pool_submit(pool,(worker_pool_job_t){expand_q2,jobs+i})) expand_q2(jobs+i);
    }
}

// gate+up share one input. The down projection has an independent input.
int qstream_hmx_q2_probe(remote_handle64 h,const unsigned char *w,int nw,
                         const unsigned char *input,int nx,int k,int rows,
                         unsigned char *out,int ny,int64 *us,int nt) {
    if ((k!=2048 && k!=512) || rows<32 || rows>512 || rows%32) return 22;
    const int n=k==2048?1024:2048;
    if(!w || !input || !out || !us || nt!=3 || nx!=rows*k*2 || ny!=rows*n*2 ||
       nw!=n/32*(k/256)*PANEL_BYTES || (((uintptr_t)w|(uintptr_t)out)&127)) return 22;
    HmxMemory *mem=qstream_hmx_memory(h);
    int bank_bytes=256*k*2;
    int rc=reserve(mem,(void *)(uintptr_t)h,nx+2*bank_bytes+8192);
    if(rc) return rc;
    compute_res_hmx_mutex_t mutex={0};
    int modern=HAP_compute_res_hmx_lock(mem->id)!=0;
    if(modern && (rc=HAP_compute_res_hmx_lock3(mem->id,HAP_COMPUTE_RES_HMX_NON_SHARED,&mutex,100000))) return rc;
    uint64_t start=HAP_perf_get_time_us(), wait=0, math=0;
    unsigned char *a=mem->base,*bank[2]={a+nx,a+nx+bank_bytes};
    unsigned char *tile=bank[1]+bank_bytes;
    __fp16 *bias=(__fp16 *)(tile+2048);
    for(int j=0;j<128;++j) bias[j]=(j<64 && !(j&1))?1.f:0.f;
#ifdef Q2_TILE_IO
    if(input == a) { /* already packed in VTCM */ }
    else if(!((uintptr_t)input&127)) {
        for(int i=0;i<nx/128;++i)
            ((HVX_Vector*)a)[i]=((const HVX_Vector*)input)[i];
    } else
#endif
    memcpy(a,input,nx);
    worker_pool_context_t pool=qstream_hmx_workers(h);
    Q2Task tasks[8];
    worker_synctoken_t done;
    expand_stripe(pool,tasks,&done,w,bank[0],k);
    for(int s=0;s<n/256;++s) {
        uint64_t t=HAP_perf_get_time_us();
        worker_pool_synctoken_wait(&done);
        wait+=HAP_perf_get_time_us()-t;
        if(s+1<n/256) expand_stripe(pool,tasks,&done,w+(s+1)*8*(k/256)*PANEL_BYTES,bank[(s+1)&1],k);
        t=HAP_perf_get_time_us();
        if(modern) mutex.lock(mutex.mutex);
        for(int i=0;i<8;++i) for(int r=0;r<rows/32;++r) {
            Q6_mxclracc_hf();
            Q6_bias_mxmem2_A(bias);
            int step=k==2048?65536:32768;
            for(int offset=0;offset<k*64;offset+=step)
                asm volatile("{ activation.hf = mxmem(%0,%2):deep\n weight.hf = mxmem(%1,%2) }"
                     ::"r"(a+r*k*64+offset),"r"(bank[s&1]+i*k*64+offset),"r"(step-1):"memory");
            asm volatile("mxmem(%0,%1):after.hf = acc" ::"r"(tile),"r"(0):"memory");
            HVX_Vector *dst=(HVX_Vector *)(out+((8*s+i)*(rows/32)+r)*2048);
#ifdef Q2_TILE_IO
            #pragma clang loop unroll(full)
#endif
            for(int v=0;v<16;++v) dst[v]=((HVX_Vector *)tile)[v];
        }
        if(modern) mutex.unlock(mutex.mutex);
        math+=HAP_perf_get_time_us()-t;
    }
    us[0]=HAP_perf_get_time_us()-start; us[1]=wait; us[2]=math;
    if(modern) HAP_compute_res_hmx_unlock3(mem->id,HAP_COMPUTE_RES_HMX_NON_SHARED,&mutex);
    else HAP_compute_res_hmx_unlock(mem->id);
    return 0;
}

typedef struct {
    const __fp16 *gate;
    __fp16 *middle;
    int blocks,worker;
    worker_synctoken_t *done;
} ActivateTask;

#ifdef Q2_VECTOR_ACT
#include "silu-hvx.h"
#endif
static void activate_q2(void *opaque) {
    ActivateTask *j=opaque;
    for(int i=j->worker;i<j->blocks*16;i+=8) {
        const __fp16 *g=j->gate+i*1024,*u=g+512*32*j->blocks;
        __fp16 *dst=j->middle+((i%j->blocks)*16+i/j->blocks)*1024;
#ifdef Q2_VECTOR_ACT
        for(int x=0;x<1024;x+=64) {
            HVX_VectorPair a=Q6_Wsf_vcvt_Vhf(*(const HVX_Vector *)(g+x));
            HVX_VectorPair b=Q6_Wsf_vcvt_Vhf(*(const HVX_Vector *)(u+x));
            HVX_Vector lo=silu_mul(Q6_V_lo_W(a),Q6_V_lo_W(b));
            HVX_Vector hi=silu_mul(Q6_V_hi_W(a),Q6_V_hi_W(b));
            // v81 conversion takes even lanes first, odd lanes second.
            *(HVX_Vector *)(dst+x)=Q6_Vhf_vcvt_VsfVsf(lo,hi);
        }
#else
        for(int x=0;x<1024;++x) {
            float a=g[x];
            dst[x]=(a/(1.f+expf(-a)))*(float)u[x];
        }
#endif
    }
    worker_pool_synctoken_jobdone(j->done);
}

// One expert per call, including temporary storage, transition between
// the two blocked layouts, SiLU, and both HMX lock acquisitions.
int qstream_hmx_q2_ffn(remote_handle64 h,const unsigned char *w,int nw,
                       const unsigned char *input,int nx,int rows,
                       unsigned char *out,int ny,int64 *us,int nt) {
    if(rows<32 || rows>512 || rows%32 || nw!=PANEL_EXPERT || !w || !input || !out ||
       nx!=rows*4096 || ny!=nx || !us || nt!=4) return 22;
    uint64_t start=HAP_perf_get_time_us();
#ifdef Q2_TILE_IO
    HmxMemory *mem=qstream_hmx_memory(h);
    int offset=rows*4096+2*256*2048*2+8192;
    int init=reserve(mem,(void *)(uintptr_t)h,offset+rows*3072);
    if(init) return init;
    unsigned char *tmp=mem->base+offset;
#else
    unsigned char *tmp=memalign(128,rows*3072);
#endif
    if(!tmp) return 12;
    unsigned char *mid=tmp+rows*2048;
    int64 a[3],b[3];
    int rc=qstream_hmx_q2_probe(h,w,2*PANEL_MATRIX,input,nx,2048,rows,tmp,rows*2048,a,3);
    if(!rc) {
        uint64_t begin=HAP_perf_get_time_us();
        ActivateTask tasks[8];
        worker_synctoken_t done;
        worker_pool_synctoken_init(&done,8);
        worker_pool_context_t pool=qstream_hmx_workers(h);
        for(int i=0;i<8;++i) {
            tasks[i]=(ActivateTask){(const __fp16 *)tmp,(__fp16 *)mid,rows/32,i,&done};
            if(worker_pool_submit(pool,(worker_pool_job_t){activate_q2,tasks+i})) activate_q2(tasks+i);
        }
        worker_pool_synctoken_wait(&done);
        us[2]=HAP_perf_get_time_us()-begin;
        rc=qstream_hmx_q2_probe(h,w+2*PANEL_MATRIX,PANEL_MATRIX,mid,rows*1024,512,rows,out,ny,b,3);
    }
#ifndef Q2_TILE_IO
    free(tmp);
#endif
    if(!rc) {
        us[0]=HAP_perf_get_time_us()-start;
        us[1]=a[0];
        us[3]=b[0];
    }
    return rc;
}

typedef struct {
    HVX_Vector *dst;
    const float *x;
    const int *positions;
    int count, rows, lane;
    worker_synctoken_t *done;
} Q2Gather;

static void gather_q2(void *opaque) {
    Q2Gather *job=opaque;
    // Each worker owns one pair in each 16-row strip. Extra rows are
    // never scattered. Keep padded reads independent of user data.
    HVX_Vector zero=Q6_V_vzero();
    for(int r=2*job->lane;r<job->rows;r+=16) {
        HVX_Vector *dst=job->dst+(r/32*64)*16+r%32/2;
        if (r>=job->count) {
            for(int c=0;c<64;++c) dst[c*16]=zero;
            continue;
        }
        const float *p=job->x+(job->positions[r]/TOP)*HIDDEN;
        const float *q=r+1<job->count ? job->x+(job->positions[r+1]/TOP)*HIDDEN : p;
        if (!((uintptr_t)p&127)) {
            const HVX_Vector *u=(const HVX_Vector *)p,*v=(const HVX_Vector *)q;
            for(int c=0;c<64;++c) dst[c*16]=Q6_Vhf_vcvt_VsfVsf(u[c],v[c]);
        } else {
            const HVX_UVector *u=(const HVX_UVector *)p,*v=(const HVX_UVector *)q;
            for(int c=0;c<64;++c) dst[c*16]=Q6_Vhf_vcvt_VsfVsf(u[c],v[c]);
        }
    }
    worker_pool_synctoken_jobdone(job->done);
}

// A single shared workspace serves all hot slots sequentially. The source
// rows can be arbitrarily ordered. VTCM data never outlives the request.
int hmx_routed_ffn(remote_handle64 h, const unsigned char *w, const float *x,
                   const int *positions, int count, float **out, unsigned long long *stats) {
    if (count < 1 || count > EXPERT_MAX_ROWS) return 22;
    const int rows=(count+31)&~31;
    const int offset=2*256*2048*2+8192+EXPERT_MAX_ROWS*(4096+3072);
    HmxMemory *mem=qstream_hmx_memory(h);
    uint64_t start=HAP_perf_get_time_us();
    int rc=reserve(mem,(void *)(uintptr_t)h,offset+EXPERT_MAX_ROWS*4096);
    if(rc) return rc;
    HVX_Vector *a=(HVX_Vector *)mem->base;
    HVX_Vector *b=(HVX_Vector *)(mem->base+offset);
    worker_pool_context_t pool=qstream_hmx_workers(h);
    Q2Gather pack[8];
    worker_synctoken_t done;
    worker_pool_synctoken_init(&done,8);
    for(int i=0;i<8;++i) {
        pack[i]=(Q2Gather){a,x,positions,count,rows,i,&done};
        if(worker_pool_submit(pool,(worker_pool_job_t){gather_q2,pack+i})) gather_q2(pack+i);
    }
    worker_pool_synctoken_wait(&done);
    uint64_t packed=HAP_perf_get_time_us();
    int64 times[4];
    rc=qstream_hmx_q2_ffn(h,w,PANEL_EXPERT,mem->base,rows*4096,rows,
                           (unsigned char *)b,rows*4096,times,4);
    if(rc) return rc;
    uint64_t scatter=HAP_perf_get_time_us();
    for(int r=0;r<count;r+=2) {
        HVX_Vector *p=(HVX_Vector *)out[r];
        HVX_Vector *q=r+1<count ? (HVX_Vector *)out[r+1] : NULL;
        for(int c=0;c<64;++c) {
            HVX_VectorPair pair=Q6_Wsf_vcvt_Vhf(b[(c*(rows/32)+r/32)*16+r%32/2]);
            p[c]=Q6_V_lo_W(pair);
            if(q) q[c]=Q6_V_hi_W(pair);
        }
    }
    uint64_t end=HAP_perf_get_time_us();
    ++stats[Q2_GROUPS];
    stats[Q2_EDGES]+=count;
    stats[Q2_PADDED]+=rows;
    stats[Q2_PACK_US]+=packed-start;
    stats[Q2_GATE_US]+=times[1];
    stats[Q2_ACT_US]+=times[2];
    stats[Q2_DOWN_US]+=times[3];
    stats[Q2_SCATTER_US]+=end-scatter;
    stats[Q2_TOTAL_US]+=end-start;
    return 0;
}
