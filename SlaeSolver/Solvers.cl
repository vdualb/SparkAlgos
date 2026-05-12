#if defined(USE_DOUBLE)
    #define real double
    #define real4 double4
    #if !defined(CUDA)
        #pragma OPENCL EXTENSION cl_khr_fp64 : enable
    #endif
#else
    #define real float
    #define real4 float4
#endif

// y = y^-1/2
__kernel void BLAS_rsqrt
(
    __global real *y,
    const int n
)
{
    uint i = get_global_id(0);
    if (i < n)
    {
        y[i] = rsqrt(y[i]);
    }
}

__kernel void VecMul
(
    __global real *y,
    const __global real *x,
    const int n
)
{
    #pragma unroll
    for (int w = 0; w < 4; w++)
    {
        uint i = w*get_global_size(0) + get_global_id(0);
        if (i < n)
        {
            y[i] *= x[i];
        }
    }
}

__kernel void BiCGSTAB_p
(
    __global real *p,
    __global const real *r,
    __global const real *nu,
    const real w,
    const real beta,
    const int n
)
{
    uint i = get_global_id(0);
    if (i < n)
    {
        p[i] = r[i] + beta * (p[i] - w*nu[i]);
    }
}
