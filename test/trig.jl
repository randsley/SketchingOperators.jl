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
