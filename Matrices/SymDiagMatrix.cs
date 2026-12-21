using SparkCompute;
using static SparkCompute.MainHandle;

namespace SparkAlgos.Matrices;
using Types;

public ref struct SymDiagMatrixRef : IMatrixContainer
{
    public required Span<Real> d3;
    public required Span<Real> d2;
    public required Span<Real> d1;
    public required Span<Real> d0;
    public required Span<Real> Di;

    public required int Gap;
    
    public int Size => Di.Length;
}


public class SymDiagMatrix : IMatrix
{
#if USE_DOUBLE
    readonly string DefineUseDouble = "#define USE_DOUBLE";
#else
    readonly string DefineUseDouble = string.Empty;
#endif
    // diagonal
    public IComputeBuffer<Real> d3;
    public IComputeBuffer<Real> d2;
    public IComputeBuffer<Real> d1;
    public IComputeBuffer<Real> d0;
    // Основная диагональ
    public IComputeBuffer<Real> Di;

    // d0 находятся "вплотную" к основной диагонали
    // d1, d2, d3 находятся стоят "вплотную" друг к другу
    // d1 смещена на Gap элементов от d0.
    // Например, если они находятся вплотную друг к друг,
    // то Gap == 1.
    public int Gap;

    public int Size => Di.Length;
    IComputeBuffer<Real> IMatrix.Di => Di;

    static IKernel? kernMul;

    public SymDiagMatrix(SymDiagMatrixRef matrix)
    {
        d3 = SCHandle.CreateBuffer<Real>(matrix.d3, BufferFlags.OnDevice);
        d2 = SCHandle.CreateBuffer<Real>(matrix.d2, BufferFlags.OnDevice);
        d1 = SCHandle.CreateBuffer<Real>(matrix.d1, BufferFlags.OnDevice);
        d0 = SCHandle.CreateBuffer<Real>(matrix.d0, BufferFlags.OnDevice);
        Di = SCHandle.CreateBuffer<Real>(matrix.Di, BufferFlags.OnDevice);
    
        Gap = matrix.Gap;
    }

    public void Mul(IComputeBuffer<Real> vec, IComputeBuffer<Real> res)
    {
        if (kernMul == null)
        {
            var support = SCHandle.CreateProgram("Matrices/SymDiagMatrix.cl", DefineUseDouble);
            var localWork = new NDRange(SCHandle.Preferred1D);

            kernMul = support.GetKernel(
                "SymDiagMul",
                new NDRange((nuint)vec.Length).PadTo(SCHandle.Preferred1D),
                localWork
            );
            OnDeinit += () =>
            {
                kernMul.Dispose();
                kernMul = null;
            };
        }
            kernMul.GlobalWork = new NDRange((nuint)vec.Length).PadTo(SCHandle.Preferred1D);
            kernMul.SetArg(0, d3);
            kernMul.SetArg(1, d2);
            kernMul.SetArg(2, d1);
            kernMul.SetArg(3, d0);
            kernMul.SetArg(4, Di);
            kernMul.SetArg(5, vec.Length);
            kernMul.SetArg(6, Gap);

        kernMul.SetArg(7, vec);
        kernMul.SetArg(8, res);

        kernMul.Execute();
    }
}
