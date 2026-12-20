using SparkCompute;

namespace SparkAlgos;

public readonly record struct C(Real Re, Real Im)
{
    public static implicit operator C((Real Re, Real Im) value) => new(value.Re, value.Im);
    public static C operator +(C a, C b) => new(a.Re + b.Re, a.Im + b.Im);
    public static C operator -(C a) => new(-a.Re, -a.Im);
    public static C operator *(C a, C b) => new(a.Re * b.Re - a.Im * b.Im, a.Re * b.Im + a.Im * b.Re);
    public static C operator /(C a, C b)
    {
        Real den = b.Re * b.Re + b.Im * b.Im;
        return new((a.Re * b.Re + a.Im * b.Im) / den,
            (a.Im * b.Re - a.Re * b.Im) / den);
    }
}

public class Blas
{
    static Blas? instance = null;

    public static Blas GetInstance()
    {
        if (instance == null)
        {
            instance = new Blas();
            Core.OnDeinit += () =>
            {
                instance._dot1.Dispose();
                instance._dot2.Dispose();
                instance._scale.Dispose();
                instance._axpy.Dispose();
                instance._devScale.Dispose();
                instance._devAxpy.Dispose();
                instance._complexDot.Dispose();
                instance._complexDotEpilogue.Dispose();
                instance._complexAxpy.Dispose();
                instance._complexScale.Dispose();
                instance._solvers.Dispose();
                
                instance = null;
            };
        }

        return instance;
    }

    Kernel _dot1;
    Kernel _dot2;
    Kernel _scale;
    Kernel _axpy;
    Kernel _devScale;
    Kernel _devAxpy;
    Kernel _complexDot;
    Kernel _complexDotEpilogue;
    Kernel _complexAxpy;
    Kernel _complexScale;
    ComputeProgram _solvers;

    // probably not the most elegant solution, but it
    // avoids hidden allocation and passing scratch buffers
    // via paramenters
    // number means the minimum required length
    // Caller-owned scratch buffers. Scratch128 is used by complex reductions;
    // Scratch64 is also used for the two-value complex result.
    public ComputeBuffer<Real>? Scratch128 { get; set; }
    public ComputeBuffer<Real>? Scratch64 { get; set; }
    public ComputeBuffer<Real>? Scratch1 { get; set; }

    private Blas()
    {
        var localWork = new NDRange(Core.Prefered1D);

#if USE_DOUBLE
        _solvers = ComputeProgram.FromFilename("Blas.cl", "#define USE_DOUBLE");
#else
        _solvers = ComputeProgram.FromFilename("Blas.cl");
#endif

        _dot1 = _solvers.GetKernel(
            "Xdot",
            globalWork: new(32*32*2),
            localWork: new(32)
        );
        _dot2 = _solvers.GetKernel(
            "XdotEpilogue",
            globalWork: new(32),
            localWork: new(32)
        );
        // global work: not nice
        _scale = _solvers.GetKernel(
            "BLAS_scale",
            globalWork: new(1),
            localWork: localWork
        );
        _axpy = _solvers.GetKernel(
            "BLAS_axpy",
            globalWork: new(1),
            localWork: localWork
        );
        _devScale = _solvers.GetKernel(
            "BLAS_scale_dev",
            globalWork: new(1),
            localWork: localWork
        );
        _devAxpy = _solvers.GetKernel(
            "BLAS_axpy_dev",
            globalWork: new(1),
            localWork: localWork
        );
        _complexDot = _solvers.GetKernel(
            "BLAS_complex_dot",
            globalWork: new(32 * 32 * 2),
            localWork: new(32)
        );
        _complexDotEpilogue = _solvers.GetKernel(
            "BLAS_complex_dot_epilogue",
            globalWork: new(32),
            localWork: new(32)
        );
        _complexAxpy = _solvers.GetKernel(
            "BLAS_complex_axpy",
            globalWork: new(32),
            localWork: localWork
        );
        _complexScale = _solvers.GetKernel(
            "BLAS_complex_scale",
            globalWork: new(32),
            localWork: localWork
        );
    }

    /// requires scratch64 and scratch1
    public Real Dot(ComputeBuffer<Real> x, ComputeBuffer<Real> y)
    {
        _dot1.SetArg(0, x.Length);
        _dot1.SetArg(1, x);
        _dot1.SetArg(2, y);
        _dot1.SetArg(3, Scratch64!);
        _dot1.Execute();

        _dot2.SetArg(0, Scratch64!);
        _dot2.SetArg(1, Scratch1!);
        _dot2.Execute();

        Span<Real> flt_span = stackalloc Real[1];
        Scratch1!.DeviceReadTo(flt_span);

        return flt_span[0];
    }

    /// результат остаётся в dst (на устройстве).
    /// dst должен иметь длину 1. Требует Scratch64 и Scratch1 так же, как Dot.
    public void DotToDevice(ComputeBuffer<Real> x, ComputeBuffer<Real> y, ComputeBuffer<Real> dst)
    {
        _dot1.SetArg(0, x.Length);
        _dot1.SetArg(1, x);
        _dot1.SetArg(2, y);
        _dot1.SetArg(3, Scratch64!);
        _dot1.Execute();

        _dot2.SetArg(0, Scratch64!);
        _dot2.SetArg(1, dst);
        _dot2.Execute();
    }

    public void Scale(Real a, ComputeBuffer<Real> y)
    {
        _scale.GlobalWork = new NDRange((nuint)y.Length).PadTo(Core.Prefered1D);
        _scale.SetArg(0, a);
        _scale.SetArg(1, y);
        _scale.SetArg(2, y.Length);

        _scale.Execute();
    }

    /// y *= a[0], a — буфер длины 1
    public void Scale(ComputeBuffer<Real> a, ComputeBuffer<Real> y)
    {
        _devScale.GlobalWork = new NDRange((nuint)y.Length).PadTo(Core.Prefered1D);
        _devScale.SetArg(0, a);
        _devScale.SetArg(1, y);
        _devScale.SetArg(2, y.Length);

        _devScale.Execute();
    }

    /// Unconjugated dot product of interleaved complex vectors.
    public C ComplexDot(ComputeBuffer<Real> x, ComputeBuffer<Real> y)
    {
        if (x.Length != y.Length || (x.Length & 1) != 0)
            throw new ArgumentException("Complex dot requires equal, even-length vectors");

        _complexDot.SetArg(0, x);
        _complexDot.SetArg(1, y);
        _complexDot.SetArg(2, Scratch128!);
        _complexDot.SetArg(3, x.Length / 2);
        _complexDot.Execute();

        _complexDotEpilogue.SetArg(0, Scratch128!);
        _complexDotEpilogue.SetArg(1, Scratch64!);
        _complexDotEpilogue.Execute();

        Span<Real> res = stackalloc Real[2];
        Scratch64!.DeviceReadTo(res);
        return new (res[0], res[1]);
    }

    public void ComplexAxpy(C alpha, ComputeBuffer<Real> x, ComputeBuffer<Real> y)
    {
        if (x.Length != y.Length || (x.Length & 1) != 0)
            throw new ArgumentException("Complex AXPY requires equal, even-length vectors");
        _complexAxpy.GlobalWork = new NDRange((nuint)(x.Length / 2)).PadTo(Core.Prefered1D);
        _complexAxpy.SetArg(0, alpha.Re);
        _complexAxpy.SetArg(1, alpha.Im);
        _complexAxpy.SetArg(2, x);
        _complexAxpy.SetArg(3, y);
        _complexAxpy.SetArg(4, x.Length / 2);
        _complexAxpy.Execute();
    }

    public void ComplexScale(C alpha, ComputeBuffer<Real> y)
    {
        if ((y.Length & 1) != 0)
            throw new ArgumentException("Complex scale requires an even-length vector", nameof(y));
        _complexScale.GlobalWork = new NDRange((nuint)(y.Length / 2)).PadTo(Core.Prefered1D);
        _complexScale.SetArg(0, alpha.Re);
        _complexScale.SetArg(1, alpha.Im);
        _complexScale.SetArg(2, y);
        _complexScale.SetArg(3, y.Length / 2);
        _complexScale.Execute();
    }

    /// y += a*x
    public void Axpy(Real a, ComputeBuffer<Real> x, ComputeBuffer<Real> y)
    {
        _axpy.GlobalWork = new NDRange((nuint)y.Length).PadTo(Core.Prefered1D);
        _axpy.SetArg(0, a);
        _axpy.SetArg(1, x);
        _axpy.SetArg(2, y);
        _axpy.SetArg(3, y.Length);

        _axpy.Execute();
    }

    /// y += a[0] * x, a — буфер длины 1
    public void Axpy(ComputeBuffer<Real> a, ComputeBuffer<Real> x, ComputeBuffer<Real> y)
    {
        _devAxpy.GlobalWork = new NDRange((nuint)y.Length).PadTo(Core.Prefered1D);
        _devAxpy.SetArg(0, a);
        _devAxpy.SetArg(1, x);
        _devAxpy.SetArg(2, y);
        _devAxpy.SetArg(3, y.Length);

        _devAxpy.Execute();
    }
}
