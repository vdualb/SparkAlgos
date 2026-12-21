using SparkCompute;
using static SparkCompute.MainHandle;

namespace SparkAlgos.Matrices;

using SparkAlgos.Types;

public ref struct DenseMatrixRef : IMatrixContainer
{
    // Данные хранятся построчно: элемент (i, j) находится в Data[i * N + j]
    public required Span<Real> Data;
    public required int N;

    public int Size => N;
}

public sealed class DenseMatrix : IMatrix, IDisposable
{
#if USE_DOUBLE
    const string DefineUseDouble = "#define USE_DOUBLE";
#else
    const string DefineUseDouble = "";
#endif

    readonly IComputeBuffer<Real> _data;
    readonly IComputeBuffer<Real> _di;
    bool _disposed;

    static IComputeProgram? _program;
    static IKernel? _mul;

    public int Size { get; }
    public IComputeBuffer<Real> Di => _di;

    public DenseMatrix(DenseMatrixRef matrix)
    {
        Size = matrix.Size;

        // TODO: experiment with storing the matrix in column-wise order
        // for memory access efficiency
        var diagonal = new Real[Size];
        for (int i = 0; i < Size; i++)
        {
            diagonal[i] = matrix.Data[i * Size + i];
        }

        _data = SCHandle.CreateBuffer<Real>(matrix.Data, BufferFlags.OnDevice);
        _di   = SCHandle.CreateBuffer<Real>(diagonal,   BufferFlags.OnDevice);
    }

    static void EnsureProgram()
    {
        if (_program != null) return;
        _program = SCHandle.CreateProgram("Matrices/DenseMatrix.cl", DefineUseDouble);
        var localWork = new NDRange(SCHandle.Preferred1D);
        _mul = _program.GetKernel("DenseMul", new NDRange(SCHandle.Preferred1D), localWork);
        OnDeinit += () =>
        {
            _mul?.Dispose();
            _program?.Dispose();
            _mul = null;
            _program = null;
        };
    }

    public void Mul(IComputeBuffer<Real> vec, IComputeBuffer<Real> res)
    {
        EnsureProgram();
        _mul!.GlobalWork = new NDRange((nuint)Size).PadTo(SCHandle.Preferred1D);
        _mul.SetArg(0, _data);
        _mul.SetArg(1, vec);
        _mul.SetArg(2, res);
        _mul.SetArg(3, Size);
        _mul.Execute();
    }

    public void Dispose()
    {
        if (_disposed) return;
        _data.Dispose();
        _di.Dispose();
        _disposed = true;
        GC.SuppressFinalize(this);
    }
}
