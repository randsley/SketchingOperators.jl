# Mixed precision: a sketch whose element type is narrower than the data's (Float32 sketch on
# Float64 or ComplexF64 data). The sketch's entries are those of Matrix(S), in Float32; the
# product is computed in the data's type, so it matches Float64.(Matrix(S)) * A to the data's
# precision.
using SketchingOperators, LinearAlgebra, Random, SparseArrays, Test
using SketchingOperators: GaussianWorkspace, NoWorkspace

@testset "Mixed precision" begin
    d, m, n, p = 12, 3000, 7, 5
    @testset "$Sk, Float32 sketch on $W data" for Sk in (GaussianSketch, SparseSignSketch, HadamardSketch),
                                                  W in (Float64, ComplexF64)
        S = Sk(Float32, d, m; seed = 11)
        M = W.(Matrix(S))
        rng = Xoshiro(5)
        A, x, C = randn(rng, W, m, n), randn(rng, W, m), randn(rng, W, p, m)
        α, β = W(2), W(-1) / 2
        B0, D0 = randn(rng, W, d, n), randn(rng, W, p, d)
        # Each entry sums m terms; the SRHT and the Gaussian blocks add in another order than
        # the dense reference. Bound: m eps(W) relative to the norms.
        tol = m * eps(real(W))
        L = S * A
        @test eltype(L) === W
        @test isapprox(L, M * A; rtol = tol)
        @test isapprox(S * x, M * x; rtol = tol)
        @test isapprox(C * S', C * M'; rtol = tol)
        @test isapprox(mul!(copy(B0), S, A, α, β), α * M * A + β * B0; rtol = tol)
        @test isapprox(mul!(copy(D0), C, S', α, β), α * C * M' + β * D0; rtol = tol)
        wl, wr = sketch_workspace(S, A), sketch_workspace(C, S')
        @test sketch!(copy(B0), S, A, wl, α, β) ≈ mul!(copy(B0), S, A, α, β)
        @test sketch!(copy(D0), C, S', wr, α, β) ≈ mul!(copy(D0), C, S', α, β)
        @test isapprox(S * sparse(A), M * A; rtol = tol)
        if Sk === GaussianSketch
            @test wl isa GaussianWorkspace{W}
            @test_throws ArgumentError sketch!(similar(L), S, A, NoWorkspace())
        end
        # Workspace for another data type: refused where the product needs its scratch; the
        # sparse sign sketch falls back to mul!, which needs none (as for a workspace made for
        # another d).
        A32 = randn(rng, Float32, m, n)
        if Sk === SparseSignSketch
            @test sketch!(zeros(Float32, d, n), S, A32, wl) == S * A32
        else
            @test_throws ArgumentError sketch!(zeros(Float32, d, n), S, A32, wl)
        end
        nt = Threads.nthreads()
        g() = @allocated sketch!(L, S, A, wl)
        g(); g()
        @test g() <= (nt == 1 ? 0 : 1024 * nt + 8192)
    end

    @testset "$Sk: the sketch must not be wider than the data" for Sk in (GaussianSketch, SparseSignSketch, HadamardSketch)
        S = Sk(Float64, d, m; seed = 1)
        @test_throws ArgumentError S * randn(Float32, m, 2)
        @test_throws ArgumentError randn(Float32, 2, m) * S'
        @test_throws ArgumentError Sk(ComplexF64, d, m; seed = 1) * randn(m, 2)
        @test_throws ArgumentError mul!(zeros(Float32, d, 2), Sk(Float32, d, m; seed = 1), randn(m, 2))
    end

    @testset "Float32 Gaussian sketch on Float64 data embeds a subspace" begin
        # Statistical check over 50 seeds: d = 8n, so singular values of S U lie well inside
        # [0.5, 1.5] with overwhelming probability (as in statistics.jl for Float64 sketches).
        U = Matrix(qr(randn(Xoshiro(3), 4000, 10)).Q)
        σs = [svdvals(GaussianSketch(Float32, 80, 4000; seed) * U) for seed in 1:50]
        @test all(σ -> 0.5 < minimum(σ) && maximum(σ) < 1.5, σs)
        @test all(σ -> eltype(σ) === Float64, σs)
    end
end
