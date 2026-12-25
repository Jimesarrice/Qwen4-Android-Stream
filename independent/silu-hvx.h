#pragma once
static inline HVX_Vector constant_sf(float x) {
    int bits;
    memcpy(&bits,&x,4);
    return Q6_V_vsplat_R(bits);
}
static inline HVX_Vector silu_mul(HVX_Vector x,HVX_Vector up) {
    // Least-squares fit of -a/(1+exp(a)), a in [0,12], z=a/6-1.
    // Force the correction to zero for |x|>=12.
    static const float c[]={
        -.01483647f,.07397298f,-.17616035f,.25894937f,-.24940375f,.13206768f,
        .09548799f,-.3551932f,.24803976f,.14344541f,.31030108f,-1.10901348f,
        .17815248f,1.20590308f,-.65960855f,-.32939891f,.26799886f,-.02077481f};
    HVX_Vector a=Q6_Vsf_vabs_Vsf(x);
    HVX_Vector z=Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmin_VsfVsf(a,constant_sf(12.f)),
                               constant_sf(1.f/6.f)),constant_sf(1.f));
    HVX_Vector v=constant_sf(c[17]);
    #pragma clang loop unroll(full)
    for(int i=16;i>=0;--i)
        v=Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v,z),constant_sf(c[i]));
    v=Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(constant_sf(12.f),a),v,Q6_V_vzero());
    return Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmax_VsfVsf(x,Q6_V_vzero()),v),up);
}
