#if defined(USE_DOUBLE)
    #define real double
    #define real4 double4
    #pragma OPENCL EXTENSION cl_khr_fp64 : enable
#else
    #define real float
    #define real4 float4
#endif

// y = y^-1/2
kernel void BLAS_rsqrt
(
    global real *y,
    const int n
)
{
    uint i = get_global_id(0);
    if (i < n)
    {
        y[i] = rsqrt(y[i]);
    }
}

kernel void VecMul
(
    global real *y,
    const global real *x,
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

kernel void BiCGSTAB_p
(
    global real *p,
    global const real *r,
    global const real *nu,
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
