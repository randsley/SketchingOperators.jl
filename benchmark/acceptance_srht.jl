# v0.2 acceptance benchmark for the subsampled randomised Hadamard transform (SRHT), against
# dense Gaussian (1 and all BLAS threads) and sparse sign (k = 8) sketching. See
# dev/notes/v0.2-trig-transforms.md, step 7.
#
# Part 1, m = 10⁶ (m̃ = 2²⁰), n = 100, d = 200: the v0.1 comparison. The Gaussian sketch is
# d·m·8 bytes = 1.6 GB. Part 2, a sweep over d ∈ {200, 1000, 5000} at m = 2¹⁶ (no padding),
# n = 100: SRHT's cost does not grow with d, Gaussian's does. At m = 10⁶ the Gaussian sketch for
# d = 5000 would be 40 GB, so the sweep uses a smaller m (at d = 5000 it is 2.6 GB).
#
#     julia --project=benchmark benchmark/acceptance_srht.jl
using BenchmarkTools
using LinearAlgebra
using SketchingOperators

println("Machine: ", Sys.cpu_info()[1].model, ", ", Sys.CPU_THREADS, " threads, ",
        Sys.total_memory() ÷ 2^30, " GiB; Julia ", VERSION, "; ",
        BLAS.get_config().loaded_libs[1].libname |> basename)

time_it(f) = @belapsed $f() samples = 5 evals = 1 seconds = 60
fmt(t) = string(round(t, sigdigits = 3), " s")

function compare(m, n, ds; build_times = false)
    A, C = randn(m, n), randn(n, m)
    nblas = BLAS.get_num_threads()
    for d in ds
        H = HadamardSketch(d, m; seed = 1)
        P = SparseSignSketch(d, m; seed = 1)
        G = GaussianSketch(d, m; seed = 1)
        B, D = zeros(d, n), zeros(n, d)
        wl, wr = sketch_workspace(H, A), sketch_workspace(C, H')
        println("m = $m (m̃ = $(H.mpad)), n = $n, d = $d")
        if build_times
            println("  construction: SRHT ", fmt(time_it(() -> HadamardSketch(d, m; seed = 1))),
                    ", SparseSign ", fmt(time_it(() -> SparseSignSketch(d, m; seed = 1))),
                    ", Gaussian ", fmt(time_it(() -> GaussianSketch(d, m; seed = 1))))
            println("  storage: SRHT ", Base.summarysize(H), " B, SparseSign ",
                    Base.summarysize(P), " B, Gaussian ", Base.summarysize(G), " B")
        end
        for (dir, srht_ws, srht_mul, saso, gauss) in (
                ("left  S*A ", () -> sketch!(B, H, A, wl), () -> mul!(B, H, A),
                 () -> mul!(B, P, A), () -> mul!(B, G, A)),
                ("right A*S'", () -> sketch!(D, C, H', wr), () -> mul!(D, C, H'),
                 () -> mul!(D, C, P'), () -> mul!(D, C, G')))
            th, thm, tp = time_it(srht_ws), time_it(srht_mul), time_it(saso)
            BLAS.set_num_threads(1)
            tg1 = time_it(gauss)
            BLAS.set_num_threads(nblas)
            tgn = time_it(gauss)
            println("  $dir: SRHT sketch! ", fmt(th), " (mul! ", fmt(thm), "), SparseSign ", fmt(tp),
                    ", Gaussian 1 thread ", fmt(tg1), " ($(round(tg1 / th, sigdigits = 2))× SRHT), ",
                    "Gaussian $nblas threads ", fmt(tgn), " ($(round(tgn / th, sigdigits = 2))× SRHT)")
        end
        G = nothing
        GC.gc()
    end
end

println("\nPart 1")
compare(10^6, 100, (200,); build_times = true)
println("\nPart 2")
compare(2^16, 100, (200, 1000, 5000))
