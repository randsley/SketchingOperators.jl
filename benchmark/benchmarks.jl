# Benchmark suite for SketchingOperators (BenchmarkTools `SUITE` convention).
# Moderate sizes, for tracking regressions; `acceptance.jl` runs the large v0.1 comparison.
using BenchmarkTools
using LinearAlgebra
using SketchingOperators

const SUITE = BenchmarkGroup()

let m = 100_000, n = 50, d = 2n
    A = randn(m, n)     # tall: left sketching
    C = randn(n, m)     # wide: right sketching
    for (name, S) in (("Gaussian", GaussianSketch(d, m; seed = 1)),
                      ("SparseSign k=8", SparseSignSketch(d, m; seed = 1)),
                      ("Hadamard", HadamardSketch(d, m; seed = 1)))
        g = SUITE[name] = BenchmarkGroup()
        g["left  S*A"] = @benchmarkable mul!(B, $S, $A) setup = (B = zeros($d, $n))
        g["right A*S'"] = @benchmarkable mul!(B, $C, $S') setup = (B = zeros($n, $d))
        wl, wr = sketch_workspace(S, A), sketch_workspace(C, S')
        g["left  sketch!"] = @benchmarkable sketch!(B, $S, $A, $wl) setup = (B = zeros($d, $n))
        g["right sketch!"] = @benchmarkable sketch!(B, $C, $S', $wr) setup = (B = zeros($n, $d))
    end
    g = SUITE["construction"] = BenchmarkGroup()
    g["Gaussian"] = @benchmarkable GaussianSketch($d, $m; seed = 1)
    g["SparseSign k=8"] = @benchmarkable SparseSignSketch($d, $m; seed = 1)
    g["Hadamard"] = @benchmarkable HadamardSketch($d, $m; seed = 1)
end
