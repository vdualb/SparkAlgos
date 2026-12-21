using System.Diagnostics;

using SparkCompute;
using static SparkCompute.MainHandle;
using SparkAlgos.Types;

namespace SparkAlgos.SlaeSolver;

public class CgmEisenstatOCL : IDisposable, ISlaeSolver
{
    int _maxIter;
    Real _eps;

    int _n = 0; // размерность СЛАУ
    IComputeBuffer<Real> r_hat;
    IComputeBuffer<Real> r_stroke;
    IComputeBuffer<Real> p;
    IComputeBuffer<Real> t;
    IComputeBuffer<Real> Ap;
    IComputeBuffer<Real> z;
    
    IComputeBuffer<Real> dotpart;
    IComputeBuffer<Real> dotres;
    private bool disposedValue;

    public CgmEisenstatOCL(
        int maxIter,
        Real eps
    ) {
        _maxIter = maxIter;
        // TODO: уменьшение eps чтобы невязка ответа была сравнима с BicgStab
        _eps = (Real)(eps / 1e+7);

        dotpart = SCHandle.CreateBuffer<Real>(32*2, BufferFlags.OnDevice);
        dotres  = SCHandle.CreateBuffer<Real>(1, BufferFlags.OnDevice);
    }

    public static ISlaeSolver Construct(int maxIter, Real eps)
        => new CgmEisenstatOCL(maxIter, eps);

    // Выделить память для временных массивов
    // n - длина каждого массива
    public void AllocateTemps(int n)
    {
        if (n != _n)
        {
            _n = n;

            r_hat       = SCHandle.CreateBuffer<Real>(n, BufferFlags.OnDevice);
            r_stroke    = SCHandle.CreateBuffer<Real>(n, BufferFlags.OnDevice);
            p           = SCHandle.CreateBuffer<Real>(n, BufferFlags.OnDevice);
            t           = SCHandle.CreateBuffer<Real>(n, BufferFlags.OnDevice);
            Ap          = SCHandle.CreateBuffer<Real>(n, BufferFlags.OnDevice);
            z           = SCHandle.CreateBuffer<Real>(n, BufferFlags.OnDevice);
        }
    }

    public (Real discrep, int iter) Solve(IMatrix matrix, Span<Real> b, Span<Real> x)
    {
        if (matrix is IHalves m)
        {
            Console.WriteLine("Calling eisenstat");
            return SolveImpl(m, b, x);
        } else {
            throw new ArgumentException();
        }
    }
    
    static IComputeProgram? solvers;
    public (Real discrep, int iter) SolveImpl(IHalves matrix, Span<Real> b, Span<Real> x)
    {
        var sw = Stopwatch.StartNew();
        AllocateTemps(x.Length);

        var _x = SCHandle.CreateBuffer<Real>(x, BufferFlags.OnDevice);
        var _b = SCHandle.CreateBuffer<Real>(b, BufferFlags.OnDevice);

        // BiCGSTAB
        if (solvers == null)
        {
#if USE_DOUBLE
            solvers = SCHandle.CreateProgram("SlaeSolver/Solvers.cl", "#define USE_DOUBLE");
#else
            solvers = SCHandle.CreateProgram("SlaeSolver/Solvers.cl");
#endif
            //var bins = solvers.GetBinaries();
            //Console.WriteLine($"Dumping binaries, count = {bins.Length}");
            
            //for (int i = 0; i < bins.Length; i++)
            //{
            //    using var file = new FileStream($"Solvers_{i+1}.bin", FileMode.Create);
            //    file.Write(bins[i]);
            //}
            
            OnDeinit += () =>
            {
                solvers.Dispose();
                solvers = null;
            };
        }

        var kernVecMul = solvers.GetKernel(
            "VecMul",
            new NDRange((nuint)_x.Length/4).PadTo(SCHandle.Preferred1D),
            new(SCHandle.Preferred1D)
        );
        IEvent VecMulExecute(IComputeBuffer<Real> _res, IComputeBuffer<Real> _x) {
            kernVecMul.SetArg(0, _res);
            kernVecMul.SetArg(1, _x);
            kernVecMul.SetArg(2, _res.Length);
            return kernVecMul.Execute();
        }

        var sw_invL = new Stopwatch();
        var sw_invU = new Stopwatch();

        // TODO: set scratch buffers once per SBlas instance
        var SBlas = SparkAlgos.Blas.GetInstance();
        SBlas.Scratch64 = dotpart;
        SBlas.Scratch1 = dotres;

        Trace.WriteLine($"OpenCL prepare: {sw.ElapsedMilliseconds}ms");

        // 6a
        matrix.Mul(_x, r_stroke);
        _b.CopyDeviceTo(r_hat);
        SBlas.Axpy(-1, r_stroke, r_hat);
        matrix.InvLMul(r_hat);
        
        // 6b
        r_hat.CopyDeviceTo(r_stroke);
        VecMulExecute(r_stroke, matrix.Di);
        r_stroke.CopyDeviceTo(p);

        // precompute rr0
        var rr0 = SBlas.Dot(r_hat, r_stroke);
        var bb = SBlas.Dot(_b, _b);
        
        int iter = 0;
        for (; iter < _maxIter; iter++)
        {
            // 6c
            // t:
            p.CopyDeviceTo(t);
            sw_invU.Start();
            matrix.InvUMul(t);
            sw_invU.Stop();
            // Ap:
            t.CopyDeviceTo(Ap);
            VecMulExecute(Ap, matrix.Di);
            SBlas.Scale(-1, Ap);
            SBlas.Axpy(1, p, Ap);
            sw_invL.Start();
            matrix.InvLMul(Ap);
            sw_invL.Stop();
            SBlas.Axpy(1, t, Ap);
            // alpha:
            var pAp = SBlas.Dot(p, Ap);
            var alpha = rr0 / pAp;
            
            // 6d
            SBlas.Axpy(alpha, t, _x);

            // 6e
            SBlas.Axpy(-alpha, Ap, r_hat);

            // 6g.1
            r_hat.CopyDeviceTo(r_stroke);
            VecMulExecute(r_stroke, matrix.Di);

            // 6g.2
            var rr1 = SBlas.Dot(r_hat, r_stroke);
            var b_hat = rr1 / rr0;

            // 6h
            SBlas.Scale(b_hat, p);
            SBlas.Axpy(1, r_stroke, p);

            rr0 = rr1;

            var rr = SBlas.Dot(r_hat, r_hat);
            if (rr / bb < _eps)
            {
                break;
            }
        }

        Trace.WriteLine($"InvL time {sw_invL.ElapsedMilliseconds} ms");
        Trace.WriteLine($"InvU time {sw_invU.ElapsedMilliseconds} ms");

        matrix.Mul(_x, z);
        _b.CopyDeviceTo(r_hat);
        SBlas.Axpy(-1, z, r_hat);
        // BLAS.axpy(_x.Length, -1, t, r);
        var rr2 = SBlas.Dot(r_hat, r_hat);
        _x.DeviceReadTo(x);

        return (rr2, iter);
    }

    protected virtual void Dispose(bool disposing)
    {
        if (!disposedValue)
        {
            if (disposing)
            {
                // TODO: освободить управляемое состояние (управляемые объекты)
            }

            // TODO: надо вернуть обратно
            // r.Dispose();
            // r_hat.Dispose();
            // p.Dispose();
            // nu.Dispose();
            // h.Dispose();
            // s.Dispose();
            // t.Dispose();
            // dotpart.Dispose();
            // dotres.Dispose();
            // TODO: освободить неуправляемые ресурсы (неуправляемые объекты) и переопределить метод завершения
            // TODO: установить значение NULL для больших полей
            disposedValue = true;
        }
    }

    // // TODO: переопределить метод завершения, только если "Dispose(bool disposing)" содержит код для освобождения неуправляемых ресурсов
    ~CgmEisenstatOCL()
    {
        // Не изменяйте этот код. Разместите код очистки в методе "Dispose(bool disposing)".
        Dispose(disposing: false);
    }

    public void Dispose()
    {
        // Не изменяйте этот код. Разместите код очистки в методе "Dispose(bool disposing)".
        Dispose(disposing: true);
        GC.SuppressFinalize(this);
    }
}
