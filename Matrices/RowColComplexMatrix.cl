#if defined(USE_DOUBLE)
    #define real double
    #if !defined(CUDA)
        #pragma OPENCL EXTENSION cl_khr_fp64 : enable
    #endif
#else
    #define real float
#endif

__kernel void RowColComplexMul(
    const __global real* ddi,
    const __global int* idi,
    const __global int* rowOffsets,
    const __global int* rowColumns,
    const __global int* rowBlocks,
    const __global int* ijg,
    const __global real* gg,
    const __global real* x,
    __global real* y,
    const int blockRows)
{
    int i = get_global_id(0);
    if (i >= blockRows) return;

    int ib = 2 * i;
    int d0 = idi[i];
    int dw = idi[i + 1] - d0;
    real dp = ddi[d0];
    real dc = dw == 2 ? ddi[d0 + 1] : 0;
    y[ib] = dp * x[ib] - dc * x[ib + 1];
    y[ib + 1] = dc * x[ib] + dp * x[ib + 1];

    for (int q = rowOffsets[i]; q < rowOffsets[i + 1]; q++)
    {
        int j = rowColumns[q];
        int jb = 2 * j;
        int block = rowBlocks[q];
        int g0 = ijg[block];
        int width = ijg[block + 1] - g0;
        real p = gg[g0];
        real c = width == 2 ? gg[g0 + 1] : 0;
        y[ib] += p * x[jb] - c * x[jb + 1];
        y[ib + 1] += c * x[jb] + p * x[jb + 1];
    }
}

__kernel void RowColComplexApplyBlockDiag(
    const __global real* ddi,
    const __global int* idi,
    const __global real* x,
    __global real* y,
    const int blockRows)
{
    int i = get_global_id(0);
    if (i >= blockRows) return;

    int ib = 2 * i;
    int d0 = idi[i];
    int width = idi[i + 1] - d0;
    real p = ddi[d0];
    real c = width == 2 ? ddi[d0 + 1] : 0;
    real den = p * p + c * c;
    y[ib] = (p * x[ib] + c * x[ib + 1]) / den;
    y[ib + 1] = (-c * x[ib] + p * x[ib + 1]) / den;
}
