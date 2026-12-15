using SparkCompute;

namespace SparkAlgos.Matrices;

using SparkAlgos.Types;

public sealed class CSRMatrix : IMatrix, IDisposable
{
#if USE_DOUBLE
    const string DefineUseDouble = "#define USE_DOUBLE";
#else
    const string DefineUseDouble = "";
#endif

    readonly ComputeBuffer<int> _ia;
    readonly ComputeBuffer<int> _ja;
    readonly ComputeBuffer<Real> _a;
    readonly ComputeBuffer<Real> _di;
    readonly ComputeBuffer<Real>? _blockDiagonal;
    bool _disposed;

    static ComputeProgram? _program;
    static Kernel? _mul;
    static Kernel? _applyBlockDiag;

    public int Size { get; }
    public ComputeBuffer<Real> Di => _di;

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
            _blockDiagonal = new ComputeBuffer<Real>(blocks, BufferFlags.OnDevice);
        }

        _ia = new ComputeBuffer<int>(ia, BufferFlags.OnDevice);
        _ja = new ComputeBuffer<int>(ja, BufferFlags.OnDevice);
        _a = new ComputeBuffer<Real>(a, BufferFlags.OnDevice);
        _di = new ComputeBuffer<Real>(diagonal, BufferFlags.OnDevice);
    }

    static void EnsureProgram()
    {
        if (_program != null) return;
        _program = ComputeProgram.FromFilename("Matrices/CSRMatrix.cl", DefineUseDouble);
        var localWork = new NDRange(Core.Prefered1D);
        _mul = _program.GetKernel("CSRMatrixMul", new NDRange(Core.Prefered1D), localWork);
        _applyBlockDiag = _program.GetKernel("CSRMatrixApplyBlockDiag", new NDRange(Core.Prefered1D), localWork);
        Core.OnDeinit += () =>
        {
            _mul?.Dispose();
            _applyBlockDiag?.Dispose();
            _program?.Dispose();
            _mul = null;
            _applyBlockDiag = null;
            _program = null;
        };
    }

    public void Mul(ComputeBuffer<Real> vec, ComputeBuffer<Real> res)
    {
        EnsureProgram();
        _mul!.GlobalWork = new NDRange((nuint)Size).PadTo(Core.Prefered1D);
        _mul.SetArg(0, _ia);
        _mul.SetArg(1, _ja);
        _mul.SetArg(2, _a);
        _mul.SetArg(3, vec);
        _mul.SetArg(4, res);
        _mul.SetArg(5, Size);
        _mul.Execute();
    }

    public void ApplyBlockDiagonal(ComputeBuffer<Real> vec, ComputeBuffer<Real> res)
    {
        if (_blockDiagonal == null)
            throw new InvalidOperationException("Block diagonal preconditioner requires a complex-block CSR matrix");
        EnsureProgram();
        _applyBlockDiag!.GlobalWork = new NDRange((nuint)(Size / 2)).PadTo(Core.Prefered1D);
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
