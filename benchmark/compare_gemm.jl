# Each sketch against dense GEMM sketching: S materialised with Matrix(S) and applied by BLAS.
# Plan: dev/notes/v0.2-finish.md, step 4. Run once per thread count, BLAS threads matched:
#
#     for t in 1 4; do julia -t $t --project=benchmark benchmark/compare_gemm.jl; done
#
# Left sketching S * A, n = 100, d = 200, m = 10⁵ and 10⁶, Float64. The sketches go through
# sketch! with a workspace (the fastest path); dense GEMM through mul! with Matrix(S).
using BenchmarkTools
using LinearAlgebra
using SketchingOperators

nt = Threads.nthreads()
BLAS.set_num_threads(nt)
n, d = 100, 200
t(f) = @belapsed $f() samples = 5 evals = 1 seconds = 60
fmt(x) = string(round(x, sigdigits = 3), " s")

println("threads = $nt (Julia and BLAS; ", Sys.cpu_info()[1].model, ", Julia ", VERSION, ")")
for m in (10^5, 10^6)
    A, B = randn(m, n), zeros(d, n)
    println("  m = $m:")
    for S in (GaussianSketch(d, m; seed = 1), SparseSignSketch(d, m; seed = 1), HadamardSketch(d, m; seed = 1))
        ws = sketch_workspace(S, A)
        ts = t(() -> sketch!(B, S, A, ws))
        M = Matrix(S)
        tg = t(() -> mul!(B, M, A))
        println("    ", rpad(nameof(typeof(S)), 17), "sketch! ", rpad(fmt(ts), 10), " dense GEMM ", rpad(fmt(tg), 10),
                " ratio ", round(tg / ts, sigdigits = 2))
        M = nothing; GC.gc()
    end
end
