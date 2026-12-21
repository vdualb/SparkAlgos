using SparkCompute;
using static SparkCompute.MainHandle;

namespace SparkAlgos.Matrices;
using Types;

public ref struct DiagMatrixRef : IMatrixContainer
{
    // Left diagonal
    public required Span<Real> Ld3;
    public required Span<Real> Ld2;
    public required Span<Real> Ld1;
    public required Span<Real> Ld0;
    // Основная диагональ
    public required Span<Real> Di;
    // Right diagonal
    public required Span<Real> Rd0;
    public required Span<Real> Rd1;
    public required Span<Real> Rd2;
    public required Span<Real> Rd3;

    // Ld0 и Rd0 (*d0) находятся "вплотную" к основной диагонали
    // *d1, *d2, *d3 находятся стоят "вплотную" друг к другу
    // *d1 смещена на Gap элементов от *d0.
    // Например, если они находятся вплотную друг к друг,
    // то Gap == 1.
    public required int Gap;
    
    public int Size => Di.Length;
}

public class DiagMatrix : IHalves
{
#if USE_DOUBLE
    readonly string DefineUseDouble = "#define USE_DOUBLE";
#else
    readonly string DefineUseDouble = string.Empty;
#endif
    // Left diagonal
    public IComputeBuffer<Real> Ld3;
    public IComputeBuffer<Real> Ld2;
    public IComputeBuffer<Real> Ld1;
    public IComputeBuffer<Real> Ld0;
    // Основная диагональ
    public IComputeBuffer<Real> Di;
    // Right diagonal
    public IComputeBuffer<Real> Rd0;
    public IComputeBuffer<Real> Rd1;
    public IComputeBuffer<Real> Rd2;
    public IComputeBuffer<Real> Rd3;

    // Ld0 и Rd0 (*d0) находятся "вплотную" к основной диагонали
    // *d1, *d2, *d3 находятся стоят "вплотную" друг к другу
    // *d1 смещена на Gap элементов от *d0.
    // Например, если они находятся вплотную друг к друг,
    // то Gap == 1.
    public int Gap;

    public int Size => Di.Length;
    IComputeBuffer<Real> IMatrix.Di => Di;

    static IKernel? kernMul;
    static IKernel? kernLMul;
    static IKernel? kernUMul;
    static IKernel? kernInvLMul;
    static IKernel? kernInvUMul;

    public DiagMatrix(DiagMatrixRef matrix)
    {
        Ld3 = SCHandle.CreateBuffer<Real>(matrix.Ld3, BufferFlags.OnDevice);
        Ld2 = SCHandle.CreateBuffer<Real>(matrix.Ld2, BufferFlags.OnDevice);
        Ld1 = SCHandle.CreateBuffer<Real>(matrix.Ld1, BufferFlags.OnDevice);
        Ld0 = SCHandle.CreateBuffer<Real>(matrix.Ld0, BufferFlags.OnDevice);
        Di  = SCHandle.CreateBuffer<Real>(matrix.Di,  BufferFlags.OnDevice);
        Rd0 = SCHandle.CreateBuffer<Real>(matrix.Rd0, BufferFlags.OnDevice);
        Rd1 = SCHandle.CreateBuffer<Real>(matrix.Rd1, BufferFlags.OnDevice);
        Rd2 = SCHandle.CreateBuffer<Real>(matrix.Rd2, BufferFlags.OnDevice);
        Rd3 = SCHandle.CreateBuffer<Real>(matrix.Rd3, BufferFlags.OnDevice);
    
        Gap = matrix.Gap;
    }

    public void Mul(IComputeBuffer<Real> vec, IComputeBuffer<Real> res)
    {
        if (kernMul == null)
        {
            var support = SCHandle.CreateProgram("Matrices/DiagMatrix.cl", DefineUseDouble);
            var localWork = new NDRange(SCHandle.Preferred1D);

            kernMul = support.GetKernel(
                "DiagMul",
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
            kernMul.SetArg(0, Ld3);
            kernMul.SetArg(1, Ld2);
            kernMul.SetArg(2, Ld1);
            kernMul.SetArg(3, Ld0);
            kernMul.SetArg(4, Di);
            kernMul.SetArg(5, Rd0);
            kernMul.SetArg(6, Rd1);
            kernMul.SetArg(7, Rd2);
            kernMul.SetArg(8, Rd3);
            kernMul.SetArg(9, vec.Length);
            kernMul.SetArg(10, Gap);

        kernMul.SetArg(11, vec);
        kernMul.SetArg(12, res);

        kernMul.Execute();
    }
    
    public void LMul(IComputeBuffer<Real> vec, IComputeBuffer<Real> res)
    {
        if (kernLMul == null)
        {
            var support = SCHandle.CreateProgram("Matrices/DiagMatrix.cl", DefineUseDouble);
            var localWork = new NDRange(SCHandle.Preferred1D);

            kernLMul = support.GetKernel(
                "LMul",
                new NDRange((nuint)vec.Length).PadTo(SCHandle.Preferred1D),
                localWork
            );
            OnDeinit += () =>
            {
                kernLMul.Dispose();
                kernLMul = null;
            };
        }
        
        kernLMul.GlobalWork = new NDRange((nuint)vec.Length).PadTo(SCHandle.Preferred1D);
        kernLMul.SetArg(0, Ld3);
        kernLMul.SetArg(1, Ld2);
        kernLMul.SetArg(2, Ld1);
        kernLMul.SetArg(3, Ld0);
        
        kernLMul.SetArg(4, Di);
        
        kernLMul.SetArg(5, vec.Length);
        kernLMul.SetArg(6, Gap);

        kernLMul.SetArg(7, vec);
        kernLMul.SetArg(8, res);
    
        kernLMul.Execute();
    }

    public void UMul(IComputeBuffer<Real> vec, IComputeBuffer<Real> res)
    {
        if (kernUMul == null)
        {
            var support = SCHandle.CreateProgram("Matrices/DiagMatrix.cl", DefineUseDouble);
            var localWork = new NDRange(SCHandle.Preferred1D);

            kernUMul = support.GetKernel(
                "UMul",
                new NDRange((nuint)vec.Length).PadTo(SCHandle.Preferred1D),
                localWork
            );
            OnDeinit += () =>
            {
                kernUMul.Dispose();
                kernUMul = null;
            };
        }
        
        kernUMul.GlobalWork = new NDRange((nuint)vec.Length).PadTo(SCHandle.Preferred1D);
        kernUMul.SetArg(0, Rd3);
        kernUMul.SetArg(1, Rd2);
        kernUMul.SetArg(2, Rd1);
        kernUMul.SetArg(3, Rd0);
        
        kernUMul.SetArg(4, Di);
        
        kernUMul.SetArg(5, vec.Length);
        kernUMul.SetArg(6, Gap);

        kernUMul.SetArg(7, vec);
        kernUMul.SetArg(8, res);
    
        kernUMul.Execute();
    }

    public void InvLMul(IComputeBuffer<Real> inOut)
    {
        if (kernInvLMul == null)
        {
            var support = SCHandle.CreateProgram("Matrices/DiagMatrix.cl", DefineUseDouble);
            var globalWork = new NDRange(4);
            var localWork = new NDRange(4);

            kernInvLMul = support.GetKernel(
                "InvLMul",
                globalWork,
                localWork
            );
            OnDeinit += () =>
            {
                kernInvLMul.Dispose();
                kernInvLMul = null;
            };
        }
        
        kernInvLMul.SetArg(0, Ld3);
        kernInvLMul.SetArg(1, Ld2);
        kernInvLMul.SetArg(2, Ld1);
        kernInvLMul.SetArg(3, Ld0);
        
        kernInvLMul.SetArg(4, Di);
        
        kernInvLMul.SetArg(5, inOut.Length);
        kernInvLMul.SetArg(6, Gap);

        kernInvLMul.SetArg(7, inOut);
    
        kernInvLMul.Execute();
    }

    public void InvUMul(IComputeBuffer<Real> inOut)
    {
        if (kernInvUMul == null)
        {
            var support = SCHandle.CreateProgram("Matrices/DiagMatrix.cl", DefineUseDouble);
            var globalWork = new NDRange(4);
            var localWork = new NDRange(4);

            kernInvUMul = support.GetKernel(
                "InvUMul",
                globalWork,
                localWork
            );
            OnDeinit += () =>
            {
                kernInvUMul.Dispose();
                kernInvUMul = null;
            };
        }
        
        kernInvUMul.SetArg(0, Rd3);
        kernInvUMul.SetArg(1, Rd2);
        kernInvUMul.SetArg(2, Rd1);
        kernInvUMul.SetArg(3, Rd0);
        
        kernInvUMul.SetArg(4, Di);
        
        kernInvUMul.SetArg(5, inOut.Length);
        kernInvUMul.SetArg(6, Gap);

        kernInvUMul.SetArg(7, inOut);
    
        kernInvUMul.Execute();
    }
}
