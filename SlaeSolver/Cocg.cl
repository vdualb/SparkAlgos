#if defined(USE_DOUBLE)
#define real double
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#else
#define real float
#endif


__kernel void COCG_Smooth(
    const __global real* x,
    const __global real* r,
    __global real* xs,
    __global real* os,
    const real eta,
    const int n)
{
    int i = get_global_id(0);
    if (i >= n) return;
    xs[i] += eta * (x[i] - xs[i]);
    os[i] += eta * (r[i] - os[i]);
}


