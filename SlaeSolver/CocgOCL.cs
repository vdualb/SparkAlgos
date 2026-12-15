using SparkCompute;

namespace SparkAlgos.SlaeSolver;

using System.Diagnostics;
using SparkAlgos.Matrices;

public sealed class CocgOCL : IDisposable, ISlaeSolver
{
    private bool disposedValue;
    readonly int _maxIter;
    readonly Real _eps;
    int _n;

    ComputeBuffer<Real>? _r;
    ComputeBuffer<Real>? _mr;
    ComputeBuffer<Real>? _z;
    ComputeBuffer<Real>? _az;
    ComputeBuffer<Real>? _xs;
    ComputeBuffer<Real>? _os;
    Kernel? _smooth;
    ComputeBuffer<Real> _scratch128;
    ComputeBuffer<Real> _scratch64;
    ComputeBuffer<Real> _scratch1;

    public string? IterLogPath { get; set; }

#if USE_DOUBLE
    const string DefineUseDouble = "#define USE_DOUBLE";
#else
    const string DefineUseDouble = "";
#endif


    public CocgOCL(int maxIter, Real eps)
    {
        _maxIter = maxIter;
        _eps = eps;
        EnsureProgram();
        _scratch128 = new ComputeBuffer<Real>(128, BufferFlags.OnDevice);
        _scratch64 = new ComputeBuffer<Real>(64, BufferFlags.OnDevice);
        _scratch1 = new ComputeBuffer<Real>(1, BufferFlags.OnDevice);
    }

    public static ISlaeSolver Construct(int maxIter, Real eps) => new CocgOCL(maxIter, eps);

    static ComputeProgram? _program;
    static void EnsureProgram()
    {
        if (_program != null) return;
        _program = ComputeProgram.FromFilename("SlaeSolver/Cocg.cl", DefineUseDouble);
        Core.OnDeinit += () =>
        {
            _program?.Dispose();
            _program = null;
        };
    }

    public void AllocateTemps(int n)
    {
        if (n == _n) return;
        _r?.Dispose();
        _mr?.Dispose();
        _z?.Dispose();
        _az?.Dispose();
        _xs?.Dispose();
        _os?.Dispose();
        _smooth?.Dispose();
        _n = n;
        _r = new ComputeBuffer<Real>(n, BufferFlags.OnDevice);
        _mr = new ComputeBuffer<Real>(n, BufferFlags.OnDevice);
        _z = new ComputeBuffer<Real>(n, BufferFlags.OnDevice);
        _az = new ComputeBuffer<Real>(n, BufferFlags.OnDevice);
        _xs = new ComputeBuffer<Real>(n, BufferFlags.OnDevice);
        _os = new ComputeBuffer<Real>(n, BufferFlags.OnDevice);

        var localWork = new NDRange(Core.Prefered1D);
        _smooth = _program!.GetKernel("COCG_Smooth", new NDRange(Core.Prefered1D), localWork);
    }


    void Smooth(ComputeBuffer<Real> x, ComputeBuffer<Real> r, Real eta)
    {
        _smooth!.GlobalWork = new NDRange((nuint)_n).PadTo(Core.Prefered1D);
        _smooth.SetArg(0, x);
        _smooth.SetArg(1, r);
        _smooth.SetArg(2, _xs!);
        _smooth.SetArg(3, _os!);
        _smooth.SetArg(4, eta);
        _smooth.SetArg(5, _n);
        _smooth.Execute();
    }

    static Real SmoothEta(Real rr, Real o2, Real orr)
    {
        if (rr >= o2) return 0;
        Real den = o2 - 2 * orr + rr;
        return den > 0 ? Math.Clamp((o2 - orr) / den, 0, 1) : 0;
    }

    Real NormSquared(SparkAlgos.Blas blas, ComputeBuffer<Real> x) => blas.Dot(x, x);

    public (Real discrep, int iter) Solve(Types.IMatrix matrix, Span<Real> b, Span<Real> x)
    {
        var sw = Stopwatch.StartNew();
        if (matrix is not CSRMatrix cm)
            throw new ArgumentException("COCG requires a complex-block CSR device matrix", nameof(matrix));
        if ((x.Length & 1) != 0 || b.Length != x.Length)
            throw new ArgumentException("COCG requires equal, even-length interleaved vectors");
        AllocateTemps(x.Length);

        using var deviceX = new ComputeBuffer<Real>(x, BufferFlags.OnDevice);
        using var deviceB = new ComputeBuffer<Real>(b, BufferFlags.OnDevice);
        var blas = SparkAlgos.Blas.GetInstance();
        blas.Scratch128 = _scratch128;
        blas.Scratch64 = _scratch64;
        blas.Scratch1 = _scratch1;

        using var log = IterLogPath == null ? null : new StreamWriter(IterLogPath);
        log?.WriteLine("# iter rr rr_smooth");
        if (log != null) log.AutoFlush = true;

        Trace.WriteLine($"GPU prepare: {sw.ElapsedMilliseconds}ms");
        sw.Restart();
        
        cm.Mul(deviceX, _az!);
        deviceB.CopyDeviceTo(_r!);
        blas.Axpy(-1, _az!, _r!);
        _r!.CopyDeviceTo(_os!);
        deviceX.CopyDeviceTo(_xs!);
        Real bb = NormSquared(blas, deviceB);
        Real rr = NormSquared(blas, _r);
        Real initialResidual = Math.Sqrt(rr / bb);
        log?.WriteLine($"0 {initialResidual:E8} {initialResidual:E8}");
        if (initialResidual < _eps)
        {
            deviceX.DeviceReadTo(x);
            return (initialResidual, 0);
        }

        cm.ApplyBlockDiagonal(_r, _z!);
        cm.ApplyBlockDiagonal(_r, _mr!);
        C rho = blas.ComplexDot(_mr!, _r);

        int iter = 0;
        for (; iter < _maxIter; iter++)
        {
            cm.Mul(_z!, _az!);
            C alpha = rho / blas.ComplexDot(_az!, _z!);
            blas.ComplexAxpy(alpha, _z!, deviceX);
            blas.ComplexAxpy(-alpha, _az!, _r);

            rr = NormSquared(blas, _r);
            Real o2 = NormSquared(blas, _os!);
            Real orr = blas.Dot(_os!, _r);
            Real eta = SmoothEta(rr, o2, orr);
            Smooth(deviceX, _r, eta);
            Real smooth2 = NormSquared(blas, _os!);
            Real smoothResidual = Math.Sqrt(smooth2 / bb);
            log?.WriteLine($"{iter + 1} {Math.Sqrt(rr / bb):E8} {smoothResidual:E8}");
            if ((iter + 1) % 100 == 0)
                Console.WriteLine($"COCG-OCL iter={iter + 1}, rr={Math.Sqrt(rr / bb):E8}, rr_smooth={smoothResidual:E8}");

            if (Math.Sqrt(rr / bb) < _eps)
            {
                iter++;
                break;
            }

            cm.ApplyBlockDiagonal(_r, _mr!);
            C rhoNext = blas.ComplexDot(_mr!, _r);
            C beta = rhoNext / rho;
            blas.ComplexScale(beta, _z!);
            blas.ComplexAxpy(new(1, 0), _mr!, _z!);
            rho = rhoNext;
        }

        _xs!.DeviceReadTo(x);
        cm.Mul(_xs, _az!);
        deviceB.CopyDeviceTo(_r);
        blas.Axpy(-1, _az!, _r);
        rr = NormSquared(blas, _r);
        Real discrep = Math.Sqrt(rr / bb);

        Trace.WriteLine($"CocgOCL time: {sw.ElapsedMilliseconds}ms");
        
        Console.WriteLine($"Final relative residual: {discrep}, iterations: {iter}");
        return (discrep, iter);
    }

    private void Dispose(bool disposing)
    {
        if (!disposedValue)
        {
            if (disposing)
            {
                // TODO: освободить управляемое состояние (управляемые объекты)
            }

            _r?.Dispose();
            _mr?.Dispose();
            _z?.Dispose();
            _az?.Dispose();
            _xs?.Dispose();
            _os?.Dispose();
            _smooth?.Dispose();
            _scratch128?.Dispose();
            _scratch64?.Dispose();
            _scratch1?.Dispose();
            
            // TODO: освободить неуправляемые ресурсы (неуправляемые объекты) и переопределить метод завершения
            // TODO: установить значение NULL для больших полей
            disposedValue = true;
        }
    }

    ~CocgOCL()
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
