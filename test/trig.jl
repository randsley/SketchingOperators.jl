# Fast Walsh–Hadamard transform kernel (internal): against the explicit Hadamard matrix.

using LinearAlgebra, Random

using SketchingOperators: _fwht!

# Unnormalised Walsh–Hadamard matrix in natural (Sylvester) order, built by Kronecker products.
function hadamard_matrix(n::Integer)
    H = ones(Int, 1, 1)
    while size(H, 1) < n
        H = [H H; H -H]
    end
    return H
end

# The same data in higher precision, for an accurate reference H * x.
widen_data(x::AbstractArray{<:Real}) = big.(x)
widen_data(x::AbstractArray{<:Complex}) = Complex{BigFloat}.(x)

# Rounding bound from the _fwht! docstring: ‖fl(Hx) − Hx‖ ≤ log₂(m̃)·u·‖Hx‖ to first order, with
# u = eps/2. We allow log₂(m̃)·eps(T)·‖Hx‖, a factor 2 over the first-order bound to cover the
# second-order terms and the rounding of the input to T (there is none: the input is exact in T,
# and the reference is computed from it in 256-bit or wider precision).
fwht_tol(T, n, ref) = log2(n) * eps(real(T)) * norm(ref)

@testset "Fast Walsh–Hadamard transform" begin
    @testset "matches Sylvester's Hadamard matrix" begin
        for k in 0:10
            n = 2^k
            H = hadamard_matrix(n)
            @test H' * H == n * I                       # the reference itself

            # Integers: exact.
            x = rand(Xoshiro(k), -100:100, n)
            @test _fwht!(copy(x)) == H * x

            # Floating point, real and complex: within the stated bound of an accurate reference.
            for T in (Float32, Float64, ComplexF64)
                x = randn(Xoshiro(k), T, n)
                ref = setprecision(BigFloat, 256) do
                    H * widen_data(x)
                end
                y = _fwht!(copy(x))
                @test eltype(y) === T
                @test norm(widen_data(y) - ref) <= fwht_tol(T, n, ref)
            end
        end

        # BigFloat at the default 256 bits, reference at 1024 bits; small sizes (cost).
        for k in (0, 3, 8)
            n = 2^k
            H = hadamard_matrix(n)
            x = BigFloat.(randn(Xoshiro(k), n))
            ref = setprecision(BigFloat, 1024) do
                H * big.(x)
            end
            y = _fwht!(copy(x))
            @test eltype(y) === BigFloat
            @test norm(y - ref) <= fwht_tol(BigFloat, n, ref)
        end
    end

    @testset "matrix version transforms each column" begin
        n, p = 64, 5
        X = randn(Xoshiro(1), n, p)
        Y = _fwht!(copy(X))
        @test all(Y[:, c] == _fwht!(X[:, c]) for c in 1:p)     # same operations, bitwise equal
        Xi = rand(Xoshiro(2), -9:9, n, p)
        @test _fwht!(copy(Xi)) == hadamard_matrix(n) * Xi
        @test _fwht!(zeros(n, 0)) == zeros(n, 0)
    end

    @testset "twice is m̃ times the identity" begin
        x = rand(Xoshiro(3), -50:50, 512)
        @test _fwht!(_fwht!(copy(x))) == 512 * x
    end

    @testset "lengths that are not a power of 2" begin
        @test_throws ArgumentError _fwht!(zeros(3))
        @test_throws ArgumentError _fwht!(zeros(0))
        @test_throws ArgumentError _fwht!(zeros(6, 2))
    end

    @testset "no allocation" begin
        x = randn(Xoshiro(4), 1024)
        X = randn(Xoshiro(5), 1024, 4)
        _fwht!(x); _fwht!(X)
        @test (@allocated _fwht!(x)) == 0
        @test (@allocated _fwht!(X)) == 0
    end
end

@testset "HadamardSketch: construction" begin
    @testset "properties" begin
        S = HadamardSketch(16, 1000; seed = 7)
        @test S isa AbstractSketch{Float64}
        @test eltype(S) === Float64 && size(S) == (16, 1000) && size(S, 2) == 1000
        @test sprint(show, S) == "HadamardSketch(Float64, 16, 1000; seed = 7)"
        @test S.mpad == 1024 && length(S.negate) == 1000
        @test issorted(S.rows) && allunique(S.rows) && all(in(1:1024), S.rows)
        @test HadamardSketch(Float32, 16, 1000; seed = 7) isa AbstractSketch{Float32}
        @test size(S') == (1000, 16) && S'' === S
        # The constructor convention generic callers rely on: sketch(T, d, m; seed).
        sk = HadamardSketch
        @test sk(ComplexF64, 4, 9; seed = 1) isa HadamardSketch{ComplexF64}
    end

    @testset "padding edge cases" begin
        @test HadamardSketch(1, 1; seed = 1).mpad == 1
        @test HadamardSketch(3, 1024; seed = 1).mpad == 1024        # already a power of 2
        @test HadamardSketch(3, 1025; seed = 1).mpad == 2048
        S = HadamardSketch(8, 5; seed = 2)                          # d may exceed m, up to m̃
        @test S.mpad == 8 && S.rows == 1:8
    end

    @testset "reproducibility" begin
        S1 = HadamardSketch(32, 3000; seed = 11)
        S2 = HadamardSketch(32, 3000; seed = 11)
        S3 = HadamardSketch(32, 3000; seed = 12)
        @test S1.negate == S2.negate && S1.rows == S2.rows && Matrix(S1) == Matrix(S2)
        @test Matrix(S1) != Matrix(S3)
        # The element type does not change the random draws.
        @test Matrix(HadamardSketch(Float32, 32, 3000; seed = 11)) == Float32.(Matrix(S1))
    end

    @testset "Matrix(S) is (1/√d) R H D E" begin
        for (d, m) in ((1, 1), (4, 8), (6, 13), (20, 100))
            S = HadamardSketch(d, m; seed = d + m)
            H = hadamard_matrix(S.mpad)
            D = Diagonal([neg ? -1 : 1 for neg in S.negate])
            @test Matrix(S) == H[S.rows, 1:m] * D / sqrt(d)    # entries ±1/√d, exact
        end
    end

    @testset "diagonal of SᴴS is exactly 1" begin
        # Each column of S has d entries ±1/√d: the sum of their squares is 1 up to d roundings
        # of numbers ≤ 1, so within d·eps(T).
        for T in (Float32, Float64, ComplexF64)
            M = Matrix(HadamardSketch(T, 24, 200; seed = 3))
            @test maximum(abs.(diag(M' * M) .- 1)) <= 24 * eps(real(T))
        end
    end

    @testset "argument checks" begin
        @test_throws ArgumentError HadamardSketch(0, 10; seed = 1)
        @test_throws ArgumentError HadamardSketch(4, 0; seed = 1)
        @test_throws ArgumentError HadamardSketch(17, 16; seed = 1)     # d > m̃ = 16
        @test HadamardSketch(16, 9; seed = 1).mpad == 16                 # d = m̃ is allowed
        @test_throws ArgumentError HadamardSketch(4, 10; seed = -1)
    end
end
