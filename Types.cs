using SparkCompute;

namespace SparkAlgos.Types;

public interface IMatrixContainer
{
    int Size { get; }
};

public interface IMatrix
{
    int Size { get; }
    // TODO: нужно для предобуславливания.
    // Надо придумать что-то более разумное
    IComputeBuffer<Real> Di { get; }

    void Mul(IComputeBuffer<Real> vec, IComputeBuffer<Real> res);
}

public interface IHalves : IMatrix
{
    /// нижний треугольник на вектор
    void LMul(IComputeBuffer<Real> vec, IComputeBuffer<Real> res);
    /// верхний треугольник на вектор
    void UMul(IComputeBuffer<Real> vec, IComputeBuffer<Real> res);
    
    /// in-place решение L*x=f для x
    void InvLMul(IComputeBuffer<Real> inOut);
    /// in-place решение U*x=f для x
    void InvUMul(IComputeBuffer<Real> inOut);
}
