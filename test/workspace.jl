# Workspace API: sketch_workspace and sketch!.

using LinearAlgebra, Random, SparseArrays

using SketchingOperators: NoWorkspace, HadamardWorkspace, SparseSignWorkspace

@testset "Workspaces" begin
    @testset "$Sk: sketch! agrees with mul!" for Sk in (GaussianSketch, SparseSignSketch)
        S = Sk(8, 200; seed = 1)
        A = randn(Xoshiro(1), 200, 5)
        At = randn(Xoshiro(2), 5, 200)
        x = randn(Xoshiro(3), 200)
        As = sprandn(Xoshiro(4), 200, 5, 0.1)
        # Gaussian needs no scratch (sketch! is mul!, bitwise). SparseSign left sketching uses a
        # faster kernel with per-task buffers, equal to mul! up to rounding (sums of k m terms).
        @test sketch_workspace(At, S') === NoWorkspace()
        ws = sketch_workspace(S, A)
        eqv = Sk === GaussianSketch ? (==) : (x, y) -> isapprox(x, y; rtol = 8 * 200 * eps())
        @test Sk === GaussianSketch ? ws === NoWorkspace() : ws isa SparseSignWorkspace{Float64}

        @test eqv(sketch!(zeros(8, 5), S, A, ws), mul!(zeros(8, 5), S, A))
        @test eqv(sketch!(zeros(8), S, x, ws), S * x)
        @test sketch!(zeros(8, 5), S, As, ws) == S * As
        @test sketch!(zeros(5, 8), At, S', ws) == At * S'
        B0 = randn(Xoshiro(5), 8, 5)
        @test eqv(sketch!(copy(B0), S, A, ws, 2.0, 0.5), mul!(copy(B0), S, A, 2.0, 0.5))
        C0 = randn(Xoshiro(6), 5, 8)
        @test sketch!(copy(C0), At, S', ws, 2.0, 0.5) == mul!(copy(C0), At, S', 2.0, 0.5)

        # Never allocates (after warm-up), with and without α, β.
        B, C = zeros(8, 5), zeros(5, 8)
        allocs4(B, S, A, ws) = @allocated sketch!(B, S, A, ws)
        allocs6(B, S, A, ws) = @allocated sketch!(B, S, A, ws, 2.0, 0.5)
        allocs4r(C, A, Sa, ws) = @allocated sketch!(C, A, Sa, ws)
        for _ in 1:2
            allocs4(B, S, A, ws); allocs6(B, S, A, ws); allocs4r(C, At, S', ws)
        end
        @test allocs4(B, S, A, ws) == 0
        @test allocs6(B, S, A, ws) == 0
        @test allocs4r(C, At, S', ws) == 0

        # Argument checks are those of mul!.
        @test_throws DimensionMismatch sketch!(zeros(8, 5), S, randn(199, 5), ws)
        @test_throws ArgumentError sketch!(zeros(Float32, 8, 5), S, A, ws)

        # A workspace for another sketch type is rejected.
        H = HadamardSketch(8, 200; seed = 1)
        @test_throws ArgumentError sketch!(zeros(8, 5), S, A, sketch_workspace(H, A))
        @test_throws ArgumentError sketch!(zeros(5, 8), At, S', sketch_workspace(At, H'))
    end

    @testset "HadamardSketch workspace" begin
        S = HadamardSketch(8, 200; seed = 1)                    # m̃ = 256
        ws = sketch_workspace(S, randn(200, 5))
        @test ws isa HadamardWorkspace{Float64}
        @test length(ws.xs) == Threads.nthreads() && all(x -> length(x) == 256, ws.xs)
        @test size(ws.X) == (200, 1)                                      # left: one column
        @test size(sketch_workspace(S, randn(200)).X) == (200, 1)
        @test size(sketch_workspace(randn(3, 200), S').X) == (200, 3)      # right: rows of A
        @test size(sketch_workspace(randn(100, 200), S').X) == (200, 16)   # capped at 16
        @test size(sketch_workspace(randn(0, 200), S').X) == (200, 1)      # at least 1
        @test length(sketch_workspace(randn(3, 200), S').xs[1]) == 256
        @test length(sketch_workspace(S, randn(200, 5); ntasks = 3).xs) == 3
        @test length(sketch_workspace(randn(3, 200), S'; ntasks = 1).xs) == 1
        @test_throws ArgumentError sketch_workspace(S, randn(200, 5); ntasks = 0)
        @test length(sketch_workspace(SparseSignSketch(8, 200; seed = 1), randn(200, 5); ntasks = 3).at) == 3
        @test sketch_workspace(HadamardSketch(ComplexF64, 8, 200; seed = 1), randn(ComplexF64, 200, 2)) isa
              HadamardWorkspace{ComplexF64}
        # NoWorkspace is a mistake for a sketch that needs scratch, not a request to allocate.
        @test_throws ArgumentError sketch!(zeros(8, 5), S, randn(200, 5), NoWorkspace())
        @test_throws ArgumentError sketch!(zeros(5, 8), randn(5, 200), S', NoWorkspace())
    end
end
