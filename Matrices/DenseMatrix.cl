#if defined(USE_DOUBLE)
    #define real double
    #if !defined(CUDA)
        #pragma OPENCL EXTENSION cl_khr_fp64 : enable
    #endif
#else
    #define real float
#endif

// TODO: посмотреть на работы cnugteren и оптимизировать. 
// Матрица хранится построчно: элемент (i, j) находится в mat[i * n + j]
__kernel void DenseMul(
    __global const real *mat,
    __global const real *v,
    __global real *res,
    const int n)
{
    size_t row = get_global_id(0);

    if (row < n)
    {
        __global const real *r = mat + row * (size_t)n;
        real dot = 0;
        for (int j = 0; j < n; j++)
        {
            dot += r[j] * v[j];
        }
        res[row] = dot;
    }
}

// Копирует диагональ матрицы, хранящейся построчно, в отдельный буфер
__kernel void DenseDi(
    __global const real *mat,
    __global real *di,
    const int n)
{
    size_t i = get_global_id(0);

    if (i < n)
    {
        di[i] = mat[i * (size_t)n + i];
    }
}
