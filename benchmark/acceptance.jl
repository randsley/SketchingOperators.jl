# v0.1 acceptance benchmark: sparse sign (k = 8) vs dense Gaussian sketching at
# m = 10⁶, n = 100, d = 2n, at 1 BLAS thread and all BLAS threads. The Gaussian sketch alone
# is d·m·8 bytes = 1.6 GB, and the input another 0.8 GB.
#
#     julia --project=benchmark benchmark/acceptance.jl
using BenchmarkTools
using LinearAlgebra
using SketchingOperators

m, n = 10^6, 100
d = 2n
println("Machine: ", Sys.cpu_info()[1].model, ", ", Sys.CPU_THREADS, " threads; Julia ", VERSION,
        "; ", BLAS.get_config().loaded_libs[1].libname |> basename)
println("m = $m, n = $n, d = $d")

A = randn(m, n)
C = randn(n, m)
t_build_g = @belapsed GaussianSketch($d, $m; seed = 1) samples = 3 evals = 1
t_build_s = @belapsed SparseSignSketch($d, $m; seed = 1) samples = 3 evals = 1
G = GaussianSketch(d, m; seed = 1)
S = SparseSignSketch(d, m; seed = 1)
println("construction: Gaussian ", round(t_build_g, digits = 3), " s, SparseSign ",
        round(t_build_s, digits = 3), " s")

nblas = BLAS.get_num_threads()
for threads in unique((1, nblas))
    BLAS.set_num_threads(threads)
    tl_g = @belapsed mul!(B, $G, $A) setup = (B = zeros($d, $n)) samples = 5 evals = 1
    tl_s = @belapsed mul!(B, $S, $A) setup = (B = zeros($d, $n)) samples = 5 evals = 1
    tr_g = @belapsed mul!(B, $C, $(G')) setup = (B = zeros($n, $d)) samples = 5 evals = 1
    tr_s = @belapsed mul!(B, $C, $(S')) setup = (B = zeros($n, $d)) samples = 5 evals = 1
    println("BLAS threads = $threads:")
    println("  left  S*A : Gaussian ", round(tl_g, sigdigits = 3), " s, SparseSign ",
            round(tl_s, sigdigits = 3), " s, ratio ", round(tl_g / tl_s, sigdigits = 3))
    println("  right A*S': Gaussian ", round(tr_g, sigdigits = 3), " s, SparseSign ",
            round(tr_s, sigdigits = 3), " s, ratio ", round(tr_g / tr_s, sigdigits = 3))
end
BLAS.set_num_threads(nblas)
