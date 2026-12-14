# Workspace API: sketch_workspace and sketch!.

using LinearAlgebra, Random, SparseArrays

using SketchingOperators: NoWorkspace, HadamardWorkspace

@testset "Workspaces" begin
    @testset "$Sk: no scratch needed, sketch! is mul!" for Sk in (GaussianSketch, SparseSignSketch)
        S = Sk(8, 200; seed = 1)
        A = randn(Xoshiro(1), 200, 5)
        At = randn(Xoshiro(2), 5, 200)
        x = randn(Xoshiro(3), 200)
        As = sprandn(Xoshiro(4), 200, 5, 0.1)
        @test sketch_workspace(S, A) === NoWorkspace()
        @test sketch_workspace(At, S') === NoWorkspace()
        ws = sketch_workspace(S, A)

        # Same operations as mul!, so bitwise equal.
        @test sketch!(zeros(8, 5), S, A, ws) == mul!(zeros(8, 5), S, A)
        @test sketch!(zeros(8), S, x, ws) == S * x
        @test sketch!(zeros(8, 5), S, As, ws) == S * As
        @test sketch!(zeros(5, 8), At, S', ws) == At * S'
        B0 = randn(Xoshiro(5), 8, 5)
        @test sketch!(copy(B0), S, A, ws, 2.0, 0.5) == mul!(copy(B0), S, A, 2.0, 0.5)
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
        @test ws isa HadamardWorkspace{Float64} && size(ws.X) == (256, 5)
        @test size(sketch_workspace(S, randn(200)).X) == (256, 1)          # vector: width 1
        @test size(sketch_workspace(S, randn(200, 100)).X) == (256, 16)    # capped at 16
        @test size(sketch_workspace(S, randn(200, 0)).X) == (256, 1)       # at least 1
        @test size(sketch_workspace(randn(3, 200), S').X) == (256, 3)      # right: rows of A
        @test sketch_workspace(HadamardSketch(ComplexF64, 8, 200; seed = 1), randn(ComplexF64, 200, 2)) isa
              HadamardWorkspace{ComplexF64}
        # NoWorkspace is a mistake for a sketch that needs scratch, not a request to allocate.
        @test_throws ArgumentError sketch!(zeros(8, 5), S, randn(200, 5), NoWorkspace())
        @test_throws ArgumentError sketch!(zeros(5, 8), randn(5, 200), S', NoWorkspace())
    end
end
