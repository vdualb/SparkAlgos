using SparkCompute;
using static SparkCompute.MainHandle;

namespace SparkAlgos.Matrices;

using SparkAlgos.Types;

// Device representation of MathShards.RowColComplexMatrix.
// The host format stores one lower-triangular block (i, j); the expanded
// adjacency applies that block to both symmetric output rows.
public sealed class RowColComplexMatrix : IMatrix, IDisposable
{
#if USE_DOUBLE
    const string DefineUseDouble = "#define USE_DOUBLE";
#else
    const string DefineUseDouble = "";
#endif

    readonly IComputeBuffer<Real> _ddi;
    readonly IComputeBuffer<int> _idi;
    readonly IComputeBuffer<Real> _gg;
    readonly IComputeBuffer<int> _ijg;
    readonly IComputeBuffer<int> _rowOffsets;
    readonly IComputeBuffer<int> _rowColumns;
    readonly IComputeBuffer<int> _rowBlocks;
    readonly IComputeBuffer<Real> _di;
    bool _disposed;

    static IComputeProgram? _program;
    static IKernel? _mul;
    static IKernel? _applyBlockDiag;

    public int Size { get; }
    public IComputeBuffer<Real> Di => _di;

    public RowColComplexMatrix(
        ReadOnlySpan<int> idi,
        ReadOnlySpan<Real> ddi,
        ReadOnlySpan<int> ig,
        ReadOnlySpan<int> jg,
        ReadOnlySpan<int> ijg,
        ReadOnlySpan<Real> gg)
    {
        if (idi.Length == 0 || idi[0] != 0)
            throw new ArgumentException("Idi must be zero-based and start at zero", nameof(idi));
        if (ig.Length != idi.Length)
            throw new ArgumentException("Ig and Idi must have the same length");
        if (jg.Length + 1 != ijg.Length)
            throw new ArgumentException("Ijg must contain one more offset than Jg entries");
        if (idi[^1] > ddi.Length || ijg[^1] > gg.Length)
            throw new ArgumentException("Block offsets exceed value array lengths");

        int blockRows = idi.Length - 1;
        Size = blockRows * 2;

        for (int i = 0; i < blockRows; i++)
        {
            if (idi[i + 1] - idi[i] is not (1 or 2))
                throw new ArgumentOutOfRangeException(nameof(idi), "Diagonal block width must be 1 or 2");
            for (int k = ig[i]; k < ig[i + 1]; k++)
            {
                if ((uint)jg[k] >= (uint)blockRows)
                    throw new ArgumentOutOfRangeException(nameof(jg), "Block column is out of range");
                if (ijg[k + 1] - ijg[k] is not (1 or 2))
                    throw new ArgumentOutOfRangeException(nameof(ijg), "Off-diagonal block width must be 1 or 2");
            }
        }

        _idi = SCHandle.CreateBuffer<int>(idi, BufferFlags.OnDevice);
        _ddi = SCHandle.CreateBuffer<Real>(ddi, BufferFlags.OnDevice);
        _ijg = SCHandle.CreateBuffer<int>(ijg, BufferFlags.OnDevice);
        _gg  = SCHandle.CreateBuffer<Real>(gg, BufferFlags.OnDevice);

        var rowCounts = new int[blockRows];
        for (int i = 0; i < blockRows; i++)
            for (int k = ig[i]; k < ig[i + 1]; k++)
            {
                int j = jg[k];
                rowCounts[i]++;
                rowCounts[j]++;
            }

        var rowOffsets = new int[blockRows + 1];
        for (int i = 0; i < blockRows; i++)
            rowOffsets[i + 1] = rowOffsets[i] + rowCounts[i];
        var rowColumns = new int[rowOffsets[^1]];
        var rowBlocks = new int[rowOffsets[^1]];
        var rowNext = (int[])rowOffsets.Clone();
        for (int i = 0; i < blockRows; i++)
            for (int k = ig[i]; k < ig[i + 1]; k++)
            {
                int j = jg[k];
                int pos = rowNext[i]++;
                rowColumns[pos] = j;
                rowBlocks[pos] = k;
                pos = rowNext[j]++;
                rowColumns[pos] = i;
                rowBlocks[pos] = k;
            }

        _rowOffsets = SCHandle.CreateBuffer<int>(rowOffsets, BufferFlags.OnDevice);
        _rowColumns = SCHandle.CreateBuffer<int>(rowColumns, BufferFlags.OnDevice);
        _rowBlocks  = SCHandle.CreateBuffer<int>(rowBlocks, BufferFlags.OnDevice);

        var diagonal = new Real[Size];
        for (int i = 0; i < blockRows; i++)
        {
            Real value = ddi[idi[i]];
            diagonal[2 * i] = value;
            diagonal[2 * i + 1] = value;
        }
        _di = SCHandle.CreateBuffer<Real>(diagonal, BufferFlags.OnDevice);
    }

    static void EnsureProgram()
    {
        if (_program != null) return;
        _program = SCHandle.CreateProgram("Matrices/RowColComplexMatrix.cl", DefineUseDouble);
        var localWork = new NDRange(SCHandle.Preferred1D);
        _mul = _program.GetKernel("RowColComplexMul", new NDRange(SCHandle.Preferred1D), localWork);
        _applyBlockDiag = _program.GetKernel("RowColComplexApplyBlockDiag", new NDRange(SCHandle.Preferred1D), localWork);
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
        if (vec.Length != Size || res.Length != Size)
            throw new ArgumentException("Vector length does not match matrix size");
        EnsureProgram();
        _mul!.GlobalWork = new NDRange((nuint)(Size / 2)).PadTo(SCHandle.Preferred1D);
        _mul.SetArg(0, _ddi);
        _mul.SetArg(1, _idi);
        _mul.SetArg(2, _rowOffsets);
        _mul.SetArg(3, _rowColumns);
        _mul.SetArg(4, _rowBlocks);
        _mul.SetArg(5, _ijg);
        _mul.SetArg(6, _gg);
        _mul.SetArg(7, vec);
        _mul.SetArg(8, res);
        _mul.SetArg(9, Size / 2);
        _mul.Execute();
    }

    public void ApplyBlockDiagonal(IComputeBuffer<Real> vec, IComputeBuffer<Real> res)
    {
        if (vec.Length != Size || res.Length != Size)
            throw new ArgumentException("Vector length does not match matrix size");
        EnsureProgram();
        _applyBlockDiag!.GlobalWork = new NDRange((nuint)(Size / 2)).PadTo(SCHandle.Preferred1D);
        _applyBlockDiag.SetArg(0, _ddi);
        _applyBlockDiag.SetArg(1, _idi);
        _applyBlockDiag.SetArg(2, vec);
        _applyBlockDiag.SetArg(3, res);
        _applyBlockDiag.SetArg(4, Size / 2);
        _applyBlockDiag.Execute();
    }

    public void Dispose()
    {
        if (_disposed) return;
        _ddi.Dispose();
        _idi.Dispose();
        _gg.Dispose();
        _ijg.Dispose();
        _rowOffsets.Dispose();
        _rowColumns.Dispose();
        _rowBlocks.Dispose();
        _di.Dispose();
        _disposed = true;
        GC.SuppressFinalize(this);
    }
}
