#if defined(USE_DOUBLE)
    #define real double
    #if !defined(CUDA)
        #pragma OPENCL EXTENSION cl_khr_fp64 : enable
    #endif
#else
    #define real float
#endif

__kernel void CSRMatrixMul(
    const __global int* ia,
    const __global int* ja,
    const __global real* a,
    const __global real* x,
    __global real* y,
    const int n)
{
    int row = get_global_id(0);
    if (row >= n) return;
    real sum = 0;
    for (int k = ia[row]; k < ia[row + 1]; k++)
        sum += a[k] * x[ja[k]];
    y[row] = sum;
}

__kernel void CSRMatrixApplyBlockDiag(
    const __global real* diagonal,
    const __global real* x,
    __global real* y,
    const int blocks)
{
    int i = get_global_id(0);
    if (i >= blocks) return;
    int k = 2 * i;
    real p = diagonal[k];
    real c = diagonal[k + 1];
    real den = p * p + c * c;
    y[k] = (p * x[k] + c * x[k + 1]) / den;
    y[k + 1] = (-c * x[k] + p * x[k + 1]) / den;
}
