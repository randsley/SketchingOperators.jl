# Statistical properties that hold in expectation or with high probability, over many seeds.

using LinearAlgebra, Random

@testset "Statistics" begin
    # E[SᴴS] = I. Average SᴴS over N independent sketches and bound the largest entry error.
    # Per sketch, each entry of SᴴS has variance at most 2/d (Gaussian diagonal: a χ²_d/d
    # variable; Gaussian off-diagonal and SASO off-diagonal: 1/d; SASO and SRHT diagonal: exactly
    # 1; SRHT off-diagonal: a sum of d terms ±1/d sampled without replacement from m̃ terms that
    # sum to zero, so variance at most 1/d). m = 20 is padded to m̃ = 32 for SRHT.
    # So each entry of the mean has standard deviation at most σ = √(2/(dN)). With N = 2000 the
    # mean is close to normal, P(|error| > 6σ) ≈ 2e-9 per entry, and over the m² = 400 entries a
    # failure has probability below 1e-6.
    @testset "E[SᴴS] = I: $Sk{$T}" for (Sk, T) in ((GaussianSketch, Float64),
                                                   (GaussianSketch, ComplexF64),
                                                   (SparseSignSketch, Float64),
                                                   (SparseSignSketch, ComplexF64),
                                                   (HadamardSketch, Float64),
                                                   (HadamardSketch, ComplexF64))
        d, m, N = 10, 20, 2000
        G = zeros(T, m, m)
        for seed in 1:N
            M = Matrix(Sk(T, d, m; seed))
            G .+= M' * M
        end
        G ./= N
        σ = sqrt(2 / (d * N))
        @test maximum(abs, G - I) < 6σ
    end

    # Subspace embedding. U is an orthonormal m × n basis; S U should have singular values in
    # 1 ± √(n/d), the Marchenko–Pastur edges for a d × n Gaussian matrix with N(0, 1/d) entries
    # (which S U is exactly, for Gaussian S). Finite-size fluctuations push the extremes past the
    # edges: over 10⁴ seeds at m = 4096, n = 32, d ∈ {2n, 4n} the measured standard deviations
    # were ≤ 0.031 for σ_min and ≤ 0.053 for σ_max, for both sketches, and the worst overshoots
    # 0.10 and 0.17. Slack of about 6 measured standard deviations, δ_min = 0.2 and δ_max = 0.35,
    # makes a failure in 200 seeds much less likely than 1e-6.
    #
    # Two subspaces: a random one, and the coherent one spanned by the first n unit vectors (on
    # which a textbook SRHT, without the random placement P, is singular for most seeds at d = 2n;
    # see the HadamardSketch docstring). SRHT also at m = 3000, padded to m̃ = 4096. Measured for
    # SRHT over 10⁴ seeds, all four cases: sd ≤ 0.031 (σ_min) and ≤ 0.051 (σ_max), worst
    # overshoots 0.11 and 0.19, inside the same δ.
    @testset "Subspace embedding: $Sk, m = $m, $kind U, d = $(c)n" for
            (Sk, m) in ((GaussianSketch, 4096), (SparseSignSketch, 4096),
                        (HadamardSketch, 4096), (HadamardSketch, 3000)),
            kind in (:random, :coherent), c in (2, 4)
        n, nseeds = 32, 200
        d = c * n
        U = kind === :random ? Matrix(qr(randn(Xoshiro(99), m, n)).Q) : Matrix{Float64}(I, m, n)
        edge = sqrt(n / d)
        δmin, δmax = 0.2, 0.35
        B = zeros(d, n)
        smin, smax = Inf, -Inf
        for seed in 1:nseeds
            σ = svdvals!(mul!(B, Sk(d, m; seed), U))
            smin, smax = min(smin, σ[end]), max(smax, σ[1])
        end
        @test smin >= 1 - edge - δmin
        @test smax <= 1 + edge + δmax
    end
end
