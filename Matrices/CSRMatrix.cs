using SparkCompute;
using static SparkCompute.MainHandle;

namespace SparkAlgos.Matrices;

using SparkAlgos.Types;

public sealed class CSRMatrix : IMatrix, IDisposable
{
#if USE_DOUBLE
    const string DefineUseDouble = "#define USE_DOUBLE";
#else
    const string DefineUseDouble = "";
#endif

    readonly IComputeBuffer<int> _ia;
    readonly IComputeBuffer<int> _ja;
    readonly IComputeBuffer<Real> _a;
    readonly IComputeBuffer<Real> _di;
    readonly IComputeBuffer<Real>? _blockDiagonal;
    bool _disposed;

    static IComputeProgram? _program;
    static IKernel? _mul;
    static IKernel? _applyBlockDiag;

    public int Size { get; }
    public IComputeBuffer<Real> Di => _di;

    public CSRMatrix(ReadOnlySpan<int> ia, ReadOnlySpan<int> ja, ReadOnlySpan<Real> a, bool complexBlocks = false)
    {
        Size = ia.Length - 1;
        var diagonal = new Real[Size];
        for (int i = 0; i < Size; i++)
            for (int k = ia[i]; k < ia[i + 1]; k++)
                if (ja[k] == i) diagonal[i] = a[k];

        // The preconditioner needs the complex diagonal p+ic, whereas Di
        // exposes the scalar CSR diagonal (p,p).
        if (complexBlocks)
        {
            var blocks = new Real[Size];
            for (int i = 0; i < Size; i += 2)
            {
                blocks[i] = diagonal[i];
                for (int k = ia[i + 1]; k < ia[i + 2]; k++)
                    if (ja[k] == i) blocks[i + 1] = a[k];
            }
            _blockDiagonal = SCHandle.CreateBuffer<Real>(blocks, BufferFlags.OnDevice);
        }

        _ia = SCHandle.CreateBuffer<int>(ia, BufferFlags.OnDevice);
        _ja = SCHandle.CreateBuffer<int>(ja, BufferFlags.OnDevice);
        _a  = SCHandle.CreateBuffer<Real>(a, BufferFlags.OnDevice);
        _di = SCHandle.CreateBuffer<Real>(diagonal, BufferFlags.OnDevice);
    }

    static void EnsureProgram()
    {
        if (_program != null) return;
        _program = SCHandle.CreateProgram("Matrices/CSRMatrix.cl", DefineUseDouble);
        var localWork = new NDRange(SCHandle.Preferred1D);
        _mul = _program.GetKernel("CSRMatrixMul", new NDRange(SCHandle.Preferred1D), localWork);
        _applyBlockDiag = _program.GetKernel("CSRMatrixApplyBlockDiag", new NDRange(SCHandle.Preferred1D), localWork);
        OnDeinit += () =>
        {
            _mul?.Dispose();
            _applyBlockDiag?.Dispose();
            _program?.Dispose();
            _mul = null;
            _applyBlockDiag = null;
            _program = null;
        };
    }

    public void Mul(IComputeBuffer<Real> vec, IComputeBuffer<Real> res)
    {
        EnsureProgram();
        _mul!.GlobalWork = new NDRange((nuint)Size).PadTo(SCHandle.Preferred1D);
        _mul.SetArg(0, _ia);
        _mul.SetArg(1, _ja);
        _mul.SetArg(2, _a);
        _mul.SetArg(3, vec);
        _mul.SetArg(4, res);
        _mul.SetArg(5, Size);
        _mul.Execute();
    }

    public void ApplyBlockDiagonal(IComputeBuffer<Real> vec, IComputeBuffer<Real> res)
    {
        if (_blockDiagonal == null)
            throw new InvalidOperationException("Block diagonal preconditioner requires a complex-block CSR matrix");
        EnsureProgram();
        _applyBlockDiag!.GlobalWork = new NDRange((nuint)(Size / 2)).PadTo(SCHandle.Preferred1D);
        _applyBlockDiag.SetArg(0, _blockDiagonal);
        _applyBlockDiag.SetArg(1, vec);
        _applyBlockDiag.SetArg(2, res);
        _applyBlockDiag.SetArg(3, Size / 2);
        _applyBlockDiag.Execute();
    }

    public void Dispose()
    {
        if (_disposed) return;
        _ia.Dispose();
        _ja.Dispose();
        _a.Dispose();
        _di.Dispose();
        _blockDiagonal?.Dispose();
        _disposed = true;
        GC.SuppressFinalize(this);
    }
}
