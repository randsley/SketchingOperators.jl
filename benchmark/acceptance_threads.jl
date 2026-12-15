# v0.2 threading acceptance benchmark: construction and products at the thread count Julia was
# started with. See dev/notes/v0.2-threading.md. Run once per thread count:
#
#     for t in 1 2 4 8; do julia -t $t --project=benchmark benchmark/acceptance_threads.jl; done
#
# m = 10⁶, n = 100, d = 200, as in the v0.1 and SRHT benchmarks. BLAS is set to one thread: the
# Gaussian sketch's products use BLAS threads, a separate setting, and are not timed here.
using BenchmarkTools
using LinearAlgebra
using SketchingOperators

BLAS.set_num_threads(1)
m, n, d = 10^6, 100, 200
nt = Threads.nthreads()
t(f) = @belapsed $f() samples = 5 evals = 1 seconds = 60
fmt(x) = string(round(x, sigdigits = 3), " s")

A, C = randn(m, n), randn(n, m)
B, D = zeros(d, n), zeros(n, d)
P = SparseSignSketch(d, m; seed = 1)
H = HadamardSketch(d, m; seed = 1)
wl, wr = sketch_workspace(H, A), sketch_workspace(C, H')

println("threads = $nt (", Sys.cpu_info()[1].model, ", Julia ", VERSION, ")")
println("  construction: Gaussian ", fmt(t(() -> GaussianSketch(d, m; seed = 1))),
        ", SparseSign ", fmt(t(() -> SparseSignSketch(d, m; seed = 1))))
println("  SparseSign: left ", fmt(t(() -> mul!(B, P, A))), ", right ", fmt(t(() -> mul!(D, C, P'))))
println("  Hadamard:   left ", fmt(t(() -> sketch!(B, H, A, wl))), ", right ", fmt(t(() -> sketch!(D, C, H', wr))))
if nt > 4
    wl4, wr4 = sketch_workspace(H, A; ntasks = 4), sketch_workspace(C, H'; ntasks = 4)
    println("  Hadamard, ntasks = 4: left ", fmt(t(() -> sketch!(B, H, A, wl4))),
            ", right ", fmt(t(() -> sketch!(D, C, H', wr4))))
end
