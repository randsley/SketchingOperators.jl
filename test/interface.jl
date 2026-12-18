# Interface, correctness against the materialised matrix, reproducibility, errors, allocation.

using LinearAlgebra, Random, SparseArrays

const SKETCH_TYPES = (GaussianSketch, SparseSignSketch, HadamardSketch)
const ELTYPES = (Float32, Float64, ComplexF64, BigFloat)

# Products are compared with Matrix(S) * A in the same precision. Each entry of either result is
# a sum of at most m products, so both differ from the exact value by at most about
# m·eps·|S||A| (standard dot-product bound), and from each other by twice that. Frobenius
# norms bound the elementwise products.
close_to(X, Y, S, A) = norm(X - Y) <= 2 * size(S, 2) * eps(real(eltype(X))) * norm(Matrix(S)) * norm(A)

@testset "Interface" begin
    @testset "$Sk: construction and properties" for Sk in SKETCH_TYPES
        S = Sk(6, 40; seed = 1)
        @test S isa AbstractSketch{Float64}
        @test eltype(S) === Float64 && eltype(typeof(S)) === Float64
        @test size(S) == (6, 40) && size(S, 1) == 6 && size(S, 2) == 40 && size(S, 3) == 1
        @test Sk(Float32, 6, 40; seed = 1) isa AbstractSketch{Float32}
        @test Matrix(S) isa Matrix{Float64} && size(Matrix(S)) == (6, 40)

        Sa = S'
        @test Sa isa AdjointSketch{Float64,typeof(S)}
        @test size(Sa) == (40, 6) && size(Sa, 1) == 40 && eltype(Sa) === Float64
        @test Sa' === S && parent(Sa) === S
        @test Matrix(Sa) == Matrix(S)'
        @test !(S isa AbstractMatrix) && !(Sa isa AbstractMatrix)

        # The constructor convention generic callers rely on: sketch(T, d, m; seed).
        build(sketch, T) = sketch(T, 6, 40; seed = 9)
        @test Matrix(build(Sk, ComplexF64)) == Matrix(Sk(ComplexF64, 6, 40; seed = 9))
        @test eval(Meta.parse(repr(S))) isa Sk
        @test Matrix(eval(Meta.parse(repr(S)))) == Matrix(S)
        @test endswith(repr(Sa), "'")
    end

    @testset "$Sk: reproducibility" for Sk in SKETCH_TYPES
        @test Matrix(Sk(10, 300; seed = 42)) == Matrix(Sk(10, 300; seed = 42))
        @test Matrix(Sk(10, 300; seed = 42)) != Matrix(Sk(10, 300; seed = 43))
        @test Matrix(Sk(10, 300; seed = typemax(UInt64))) == Matrix(Sk(10, 300; seed = typemax(UInt64)))
        @test Matrix(Sk(10, 300; seed = UInt8(5))) == Matrix(Sk(10, 300; seed = 5))
    end

    @testset "SparseSignSketch structure" begin
        for (d, k) in ((20, 8), (20, 1), (20, 20), (3, 3), (1, 1))
            S = SparseSignSketch(d, 500; k, seed = d + k)
            M = Matrix(S)
            @test all(j -> count(!iszero, view(M, :, j)) == k, axes(M, 2))
            @test all(x -> iszero(x) || abs(x) ≈ 1 / sqrt(k), M)
            if k < d  # both signs and all rows appear
                @test any(>(0), M) && any(<(0), M)
                @test all(i -> any(!iszero, view(M, i, :)), axes(M, 1))
            end
        end
        @test SparseSignSketch(5, 10; seed = 1).k == 5    # default k = min(8, d)
        @test SparseSignSketch(50, 10; seed = 1).k == 8
    end

    @testset "$Sk{$T}: products match Matrix(S)" for Sk in SKETCH_TYPES, T in ELTYPES
        rng = Xoshiro(2024)
        d, m, n, p = 7, 60, 4, 5
        S = Sk(T, d, m; seed = 11)
        M = Matrix(S)
        A = randn(rng, T, m, n)      # left input
        C = randn(rng, T, p, m)      # right input
        x = randn(rng, T, m)
        As = sparse(A .* (rand(rng, m, n) .< 0.3))
        Cs = sparse(C .* (rand(rng, p, m) .< 0.3))

        @test close_to(S * A, M * A, S, A)
        @test close_to(S * x, M * x, S, x)
        @test S * x isa Vector{T}
        @test close_to(S * As, M * Matrix(As), S, As)
        @test S * As isa Matrix{T}
        At = copy(transpose(A))'       # adjoint input
        @test close_to(S * At, M * At, S, At)

        @test close_to(C * S', C * M', S, C)
        @test close_to(Cs * S', Matrix(Cs) * M', S, Cs)
        @test Cs * S' isa Matrix{T}

        # Five-argument mul!: B = α S A + β B, and β = 0 overwrites NaN.
        α, β = T(2), T(-1) / 2
        B0 = randn(rng, T, d, n)
        @test close_to(mul!(copy(B0), S, A, α, β), α * M * A + β * B0, S, A)
        B1 = randn(rng, T, p, d)
        @test close_to(mul!(copy(B1), C, S', α, β), α * C * M' + β * B1, S, C)
        if T <: AbstractFloat || T <: Complex
            @test close_to(mul!(fill(T(NaN), d, n), S, A, α, false), α * M * A, S, A)
            @test close_to(mul!(fill(T(NaN), p, d), C, S', α, false), α * C * M', S, C)
        end
        B = similar(A, d, n)
        @test mul!(B, S, A) === B
    end

    @testset "$Sk: argument errors" for Sk in SKETCH_TYPES
        @test_throws ArgumentError Sk(0, 10; seed = 1)
        @test_throws ArgumentError Sk(5, 0; seed = 1)
        @test_throws ArgumentError Sk(5, 10; seed = -1)
        @test_throws ArgumentError Sk(5, 10; seed = big(2)^64)
        @test_throws UndefKeywordError Sk(5, 10)

        # A sketch wider than the data, or output and input of different types (narrower
        # sketches are allowed: see mixed.jl).
        S = Sk(Float64, 5, 10; seed = 1)
        @test_throws ArgumentError S * ones(Float32, 10, 2)
        @test_throws ArgumentError ones(Float32, 3, 10) * S'
        @test_throws ArgumentError mul!(zeros(Float64, 5, 2), Sk(Float32, 5, 10; seed = 1), ones(Float32, 10, 2))
        S = Sk(5, 10; seed = 1)
        @test_throws DimensionMismatch S * ones(9, 2)
        @test_throws DimensionMismatch ones(3, 9) * S'
        @test_throws DimensionMismatch mul!(zeros(4, 2), S, ones(10, 2))
        @test_throws DimensionMismatch mul!(zeros(5, 3), S, ones(10, 2))
        @test_throws DimensionMismatch mul!(zeros(3, 4), ones(3, 10), S')
    end

    @testset "SparseSignSketch: k out of range" begin
        @test_throws ArgumentError SparseSignSketch(5, 10; k = 0, seed = 1)
        @test_throws ArgumentError SparseSignSketch(5, 10; k = 6, seed = 1)
    end

    # HadamardSketch: mul! allocates its scratch by design; sketch! is tested in trig.jl.
    @testset "$Sk: in-place products do not allocate" for Sk in (GaussianSketch, SparseSignSketch)
        allocs_left(B, S, A) = @allocated mul!(B, S, A)
        allocs_right(B, A, Sa) = @allocated mul!(B, A, Sa)
        allocs_left5(B, S, A) = @allocated mul!(B, S, A, 2.0, 0.5)
        S = Sk(20, 500; seed = 3)
        A, B = randn(500, 6), zeros(20, 6)
        C, D = randn(4, 500), zeros(4, 20)
        x, y = randn(500), zeros(20)
        for _ in 1:2  # the first round compiles
            allocs_left(B, S, A); allocs_right(D, C, S'); allocs_left5(B, S, A); allocs_left(y, S, x)
        end
        @test allocs_left(B, S, A) == 0
        @test allocs_left5(B, S, A) == 0
        @test allocs_left(y, S, x) == 0
        @test allocs_right(D, C, S') == 0
    end
end
