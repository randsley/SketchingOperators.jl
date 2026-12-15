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

# Textbook in-place transform, one pass per stage: the reference the cache-blocked _fwht! must
# match bitwise (it does the same additions in the same order per entry).
function fwht_naive!(x::AbstractVector)
    n = length(x)
    h = 1
    while h < n
        for i in 1:(2h):n, j in i:(i + h - 1)
            a, b = x[j], x[j + h]
            x[j], x[j + h] = a + b, a - b
        end
        h *= 2
    end
    return x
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

    @testset "cache-blocked kernel is bitwise the textbook one" begin
        # Sizes around the chunk length (4096 for Float64, 2048 for ComplexF64), where the
        # split between in-chunk and whole-vector stages changes, and odd numbers of stages.
        for T in (Float32, Float64, ComplexF64), k in 0:16
            x = randn(Xoshiro(k), T, 2^k)
            @test _fwht!(copy(x)) == fwht_naive!(copy(x))
        end
        x = BigFloat.(randn(Xoshiro(1), 2^9))
        @test _fwht!(copy(x)) == fwht_naive!(copy(x))
        # The shared-vector parallel transform: same bits for any task count, sizes with and
        # without a final radix-2 pass (odd and even numbers of whole-vector stages).
        for k in (12, 13, 14, 15, 17), nt in (1, 2, 3, 8)
            x = randn(Xoshiro(k), 2^k)
            @test _fwht!(copy(x), nt) == fwht_naive!(copy(x))
        end
        @test SketchingOperators._fwht_chunk(Float64) == 4096
        @test SketchingOperators._fwht_chunk(ComplexF64) == 2048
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

    @testset "Matrix(S) is (1/√d) R H P D" begin
        for (d, m) in ((1, 1), (4, 8), (6, 13), (20, 100))
            S = HadamardSketch(d, m; seed = d + m)
            H = hadamard_matrix(S.mpad)
            D = Diagonal([neg ? -1 : 1 for neg in S.negate])
            P = zeros(Int, S.mpad, m)
            for j in 1:m
                P[S.pos[j], j] = 1
            end
            @test Matrix(S) == H[S.rows, :] * P * D / sqrt(d)    # entries ±1/√d, exact
        end
    end

    @testset "positions are distinct and cover m̃ when m = m̃" begin
        S = HadamardSketch(8, 1000; seed = 4)
        @test S.pos isa Vector{Int32} && length(S.pos) == 1000
        @test allunique(S.pos) && all(in(1:1024), S.pos)
        @test sort(HadamardSketch(8, 1024; seed = 4).pos) == 1:1024
        # Uniform placement: over many seeds, input 1 lands in each half of 1:m̃ about equally.
        # Binomial(4000, 1/2) has standard deviation √1000 ≈ 31.6; 6 sd is 190.
        @test abs(count(s -> HadamardSketch(1, 100; seed = s).pos[1] <= 64, 1:4000) - 2000) < 190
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
        @test_throws ArgumentError HadamardSketch(4, 2^30 + 1; seed = 1)   # positions are Int32
    end
end

# Products against an accurate reference. Rounding (see the _fwht! docstring): per column,
# ‖fl(HDx) − HDx‖ ≤ log₂(m̃)·u·‖HDx‖ = log₂(m̃)·u·√m̃·‖x‖; sampling d of the m̃ entries keeps at most
# all of that error, and scaling by α/√d and adding to βB costs three more roundings, so
# ‖fl(B) − B‖ ≤ (log₂(m̃) + 3)·u·(√(m̃/d)·|α|·‖A‖ + |β|·‖B₀‖) to first order. The test allows eps = 2u
# in place of u.
srht_tol(S, T, α, A, β, B0) =
    (log2(S.mpad) + 3) * eps(real(T)) * (sqrt(S.mpad / S.d) * abs(α) * norm(A) + abs(β) * norm(B0))

# The same sketch with entries in extended precision (the random draws do not depend on T).
reference_matrix(S::HadamardSketch) = Matrix(HadamardSketch(Complex{BigFloat}, size(S)...; seed = S.seed))
widen_any(x) = Complex{BigFloat}.(x)

@testset "HadamardSketch: products" begin
    @testset "$T, m = $m" for T in (Float32, Float64, ComplexF64, BigFloat), m in (1, 64, 100)
        rng = Xoshiro(m)
        d = min(9, nextpow(2, m))
        n, p = 37, 21                       # 37 = 16 + 16 + 5 columns: full and partial blocks
        S = HadamardSketch(T, d, m; seed = 5)
        A, C, x = randn(rng, T, m, n), randn(rng, T, p, m), randn(rng, T, m)
        As = sparse(A .* (rand(rng, m, n) .< 0.3))
        Cs = sparse(C .* (rand(rng, p, m) .< 0.3))
        α, β = T(2), T(-1) / 2
        B0, C0 = randn(rng, T, d, n), randn(rng, T, p, d)
        At = copy(transpose(A))'

        # Products in T (BigFloat at its default precision), tolerance from eps(T) at that precision.
        results = (
            (S * A, A, 1, 0, B0, M -> M * widen_any(A)),
            (S * x, x, 1, 0, B0, M -> M * widen_any(x)),
            (S * As, As, 1, 0, B0, M -> M * widen_any(Matrix(As))),
            (S * At, A, 1, 0, B0, M -> M * widen_any(At)),
            (C * S', C, 1, 0, C0, M -> widen_any(C) * transpose(M)),        # S is real: Sᴴ = Sᵀ
            (Cs * S', Cs, 1, 0, C0, M -> widen_any(Matrix(Cs)) * transpose(M)),
            (mul!(copy(B0), S, A, α, β), A, α, β, B0, M -> α * M * widen_any(A) + β * widen_any(B0)),
            (mul!(copy(C0), C, S', α, β), C, α, β, C0,
             M -> α * widen_any(C) * transpose(M) + β * widen_any(C0)),
        )
        tols = [srht_tol(S, T, α_, In, β_, Bin) for (_, In, α_, β_, Bin, _) in results]
        errs = setprecision(BigFloat, 512) do
            M = reference_matrix(S)
            [norm(widen_any(X) - ref(M)) for (X, _, _, _, _, ref) in results]
        end
        @test all(errs .<= tols)

        @test S * A isa Matrix{T} && S * x isa Vector{T} && S * As isa Matrix{T} && C * S' isa Matrix{T}
        if T <: AbstractFloat || T <: Complex              # β = 0 overwrites NaN
            @test !any(isnan, mul!(fill(T(NaN), d, n), S, A, α, false))
            @test !any(isnan, mul!(fill(T(NaN), p, d), C, S', α, false))
        end
    end

    @testset "workspaces of any width give the same result" begin
        S = HadamardSketch(12, 300; seed = 8)
        A, C = randn(Xoshiro(1), 300, 40), randn(Xoshiro(2), 33, 300)
        B, D = S * A, C * S'
        for w in (1, 3, 16)                               # block widths 1, 3, 16
            ws = sketch_workspace(randn(w, 300), S')       # right workspace of width w
            @test sketch!(zeros(12, 40), S, A, ws) == B   # same operations per column: bitwise
            @test sketch!(zeros(33, 12), C, S', ws) == D
        end
    end

    @testset "sketch! does not allocate" begin
        S = HadamardSketch(20, 500; seed = 3)
        A, B = randn(500, 20), zeros(20, 20)
        C, D = randn(18, 500), zeros(18, 20)
        x, y = randn(500), zeros(20)
        As = sprandn(Xoshiro(1), 500, 20, 0.05)
        Cs = sprandn(Xoshiro(2), 18, 500, 0.05)
        ws = sketch_workspace(S, A)
        a4(B, S, A, ws) = @allocated sketch!(B, S, A, ws)
        a6(B, S, A, ws) = @allocated sketch!(B, S, A, ws, 2.0, 0.5)
        for _ in 1:2
            a4(B, S, A, ws); a6(B, S, A, ws); a4(y, S, x, ws); a4(D, C, S', ws)
            a4(B, S, As, ws); a4(D, Cs, S', ws)
        end
        @test a4(B, S, A, ws) == 0
        @test a6(B, S, A, ws) == 0
        @test a4(y, S, x, ws) == 0
        @test a4(D, C, S', ws) == 0
        @test a4(B, S, As, ws) == 0
        @test a4(D, Cs, S', ws) == 0
    end

    @testset "errors" begin
        S = HadamardSketch(8, 200; seed = 1)
        ws_other = sketch_workspace(HadamardSketch(8, 100; seed = 1), randn(100, 2))   # m̃ = 128
        @test_throws ArgumentError sketch!(zeros(8, 2), S, randn(200, 2), ws_other)
        ws32 = sketch_workspace(HadamardSketch(Float32, 8, 200; seed = 1), randn(Float32, 200, 2))
        @test_throws ArgumentError sketch!(zeros(8, 2), S, randn(200, 2), ws32)
        @test_throws DimensionMismatch S * randn(199, 2)
        @test_throws DimensionMismatch randn(3, 199) * S'
        @test_throws ArgumentError S * randn(Float32, 200, 2)
    end
end
