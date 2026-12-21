using SparkCompute;
using static SparkCompute.MainHandle;

namespace SparkAlgos.Matrices;
using Types;

public ref struct MsrMatrixRef : IMatrixContainer
{
    public required Span<Real> Elems;
    public required Span<Real> Di;
    public required Span<int> Ia;
    public required Span<int> Ja;

    public int Size => Di.Length;
}

public class MsrMatrix : IHalves
{
#if USE_DOUBLE
    readonly string DefineUseDouble = "#define USE_DOUBLE";
#else
    readonly string DefineUseDouble = string.Empty;
#endif
    public IComputeBuffer<Real> Elems;
    public IComputeBuffer<Real> Di;
    public IComputeBuffer<int> Ia;
    public IComputeBuffer<int> Ja;

    public int Size => Di.Length;
    IComputeBuffer<Real> IMatrix.Di => Di;

    static IKernel? kernMul;
    static IKernel? kernLMul;
    static IKernel? kernUMul;
    static IKernel? kernInvLMul;
    static IKernel? kernInvUMul;
    
    public MsrMatrix(MsrMatrixRef matrix)
    {
        Elems = SCHandle.CreateBuffer<Real>(matrix.Elems, BufferFlags.OnDevice);
        Ia    = SCHandle.CreateBuffer<int>  (matrix.Ia, BufferFlags.OnDevice);
        Ja    = SCHandle.CreateBuffer<int>  (matrix.Ja, BufferFlags.OnDevice);
        Di    = SCHandle.CreateBuffer<Real> (matrix.Di, BufferFlags.OnDevice);
    }

    public void Mul(IComputeBuffer<Real> vec, IComputeBuffer<Real> res)
    {
        if (kernMul == null)
        {
            var support = SCHandle.CreateProgram("Matrices/MsrMatrix.cl", DefineUseDouble);
            var localWork = new NDRange(SCHandle.Preferred1D);

            kernMul = support.GetKernel(
                "MsrMul",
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
            kernMul.SetArg(0, Elems);
            kernMul.SetArg(1, Di);
            kernMul.SetArg(2, Ia);
            kernMul.SetArg(3, Ja);
            kernMul.SetArg(4, vec.Length);

        kernMul.SetArg(5, vec);
        kernMul.SetArg(6, res);

        kernMul.Execute();
    }
    
    
    public void LMul(IComputeBuffer<Real> vec, IComputeBuffer<Real> res)
    {
        if (kernLMul == null)
        {
            var support = SCHandle.CreateProgram("Matrices/MsrMatrix.cl", DefineUseDouble);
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
            kernLMul.SetArg(0, Elems);
            kernLMul.SetArg(1, Di);
            kernLMul.SetArg(2, Ia);
            kernLMul.SetArg(3, Ja);
            kernLMul.SetArg(4, vec.Length);
    
        kernLMul.SetArg(5, vec);
        kernLMul.SetArg(6, res);
    
        kernLMul.Execute();
    }

    public void UMul(IComputeBuffer<Real> vec, IComputeBuffer<Real> res)
    {
        if (kernUMul == null)
        {
            var support = SCHandle.CreateProgram("Matrices/MsrMatrix.cl", DefineUseDouble);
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
            kernUMul.SetArg(0, Elems);
            kernUMul.SetArg(1, Di);
            kernUMul.SetArg(2, Ia);
            kernUMul.SetArg(3, Ja);
            kernUMul.SetArg(4, vec.Length);
    
        kernUMul.SetArg(5, vec);
        kernUMul.SetArg(6, res);
    
        kernUMul.Execute();
    }

    public void InvLMul(IComputeBuffer<Real> inOut)
    {
        if (kernInvLMul == null)
        {
            var support = SCHandle.CreateProgram("Matrices/MsrMatrix.cl", DefineUseDouble);
            var globalWork = new NDRange(128);
            var localWork = new NDRange(128);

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
            kernInvLMul.SetArg(0, Elems);
            kernInvLMul.SetArg(1, Di);
            kernInvLMul.SetArg(2, Ia);
            kernInvLMul.SetArg(3, Ja);
            kernInvLMul.SetArg(4, inOut.Length);
    
        kernInvLMul.SetArg(5, inOut);
    
        kernInvLMul.Execute();
    }

    public void InvUMul(IComputeBuffer<Real> inOut)
    {
        if (kernInvUMul == null)
        {
            var support = SCHandle.CreateProgram("Matrices/MsrMatrix.cl", DefineUseDouble);
            var globalWork = new NDRange(128);
            var localWork = new NDRange(128);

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
            kernInvUMul.SetArg(0, Elems);
            kernInvUMul.SetArg(1, Di);
            kernInvUMul.SetArg(2, Ia);
            kernInvUMul.SetArg(3, Ja);
            kernInvUMul.SetArg(4, inOut.Length);
    
        kernInvUMul.SetArg(5, inOut);
    
        kernInvUMul.Execute();
    }
}
