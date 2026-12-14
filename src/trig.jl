# Subsampled randomised trigonometric transforms (SRFT, SRHT).
#
# v0.2 plan: dev/notes/v0.2-trig-transforms.md. Step 2: the fast Walsh–Hadamard transform kernel.

"""
    _fwht!(x::AbstractVector) -> x
    _fwht!(X::AbstractMatrix) -> X

Overwrite `x` with `H * x`, where `H` is the unnormalised `m̃ × m̃` Walsh–Hadamard matrix in
natural (Sylvester) order, `H₁ = [1]`, `H₂ₙ = [Hₙ Hₙ; Hₙ -Hₙ]`, with entries ±1 and
`H' * H = m̃ * I`. For a matrix, transform each column. The length `m̃` must be a power of 2.

Cost: `m̃ log₂ m̃` additions and subtractions per column, no multiplications, so any
`T <: Number` works. In floating point, `‖fl(Hx) − Hx‖ ≤ log₂(m̃) · u · ‖Hx‖` to first order
(`u` the unit roundoff): each of the `log₂ m̃` butterfly stages rounds each entry once, and the
later stages scale every error by the same factor as the data.

This is the naive version: one pass over `x` per stage. The cache-blocked kernel (plan step 6)
must agree with it.
"""
function _fwht!(x::AbstractVector)
    Base.require_one_based_indexing(x)
    n = length(x)
    _check_pow2(n)
    h = 1
    @inbounds while h < n
        for i in 1:(2h):n, j in i:(i + h - 1)
            a = x[j]
            b = x[j + h]
            x[j] = a + b
            x[j + h] = a - b
        end
        h *= 2
    end
    return x
end

function _fwht!(X::AbstractMatrix)
    Base.require_one_based_indexing(X)
    _check_pow2(size(X, 1))
    for c in axes(X, 2)
        _fwht!(view(X, :, c))
    end
    return X
end

function _check_pow2(n::Integer)
    (n >= 1 && ispow2(n)) ||
        throw(ArgumentError("transform length must be a power of 2; got $n"))
    return nothing
end

# ---------------------------------------------------------------------------------------------
# Subsampled randomised Hadamard transform (SRHT).

"""
    HadamardSketch(T, d, m; seed)
    HadamardSketch(d, m; seed)

Subsampled randomised Hadamard transform (SRHT): the `d × m` sketch

    S = (1/√d) · R · H · D · E,

where `E` pads the input with zeros from length `m` to `m̃ = nextpow(2, m)`, `D` multiplies
it by independent random signs ±1, `H` is the unnormalised `m̃ × m̃` Walsh–Hadamard matrix
(entries ±1, `H'H = m̃ I`), and `R` keeps `d` of the `m̃` rows, chosen uniformly without
replacement. Every entry of `S` is `±1/√d`, and E[SᴴS] = I; the diagonal of SᴴS is exactly 1
for every draw.

The random signs spread out any input vector so that a few sampled rows see all of it, which is
what makes the subsampling safe [Ailon2009](@cite); the subspace-embedding analysis used here is
that of [Tropp2011](@cite) (see also [Boutsidis2013](@cite)). The Fourier variant (SRFT) is from
[Woolfe2008](@cite).

Requires `1 ≤ d ≤ m̃`. `S` is stored as the `m` signs and the `d` sorted row indices, so it
takes O(m + d) memory and O(m + d) time to build. Sketching an `m × n` matrix costs
O(n m̃ log m̃) additions, whatever `d`. `T` defaults to `Float64`. See [`AbstractSketch`](@ref)
for the interface and the meaning of `seed`.

# Examples
```jldoctest
julia> S = HadamardSketch(16, 1000; seed = 7)
HadamardSketch(Float64, 16, 1000; seed = 7)

julia> size(S)
(16, 1000)

julia> all(x -> abs(x) == 1 / 4, Matrix(S))    # every entry is ±1/√d
true
```
"""
struct HadamardSketch{T} <: AbstractSketch{T}
    d::Int
    m::Int
    mpad::Int          # m̃ = nextpow(2, m)
    negate::BitVector  # length m: D[j] = -1 where negate[j]
    rows::Vector{Int}  # length d, sorted, distinct, in 1:mpad
    seed::UInt64
end

function HadamardSketch(::Type{T}, d::Integer, m::Integer; seed::Integer) where {T<:Number}
    _check_size(d, m)
    mpad = nextpow(2, Int(m))
    d <= mpad || throw(ArgumentError(
        "need d ≤ m̃ = nextpow(2, m) = $mpad rows to sample; got d = $d"))
    s = _check_seed(seed)
    rng = _sketch_rng(s)
    d, m = Int(d), Int(m)
    negate = Random.bitrand(rng, m)
    rows = _floyd_sample!(rng, Vector{Int}(undef, d), mpad, falses(mpad))
    sort!(rows)
    return HadamardSketch{T}(d, m, mpad, negate, rows, s)
end

HadamardSketch(d::Integer, m::Integer; seed::Integer) = HadamardSketch(Float64, d, m; seed)

Base.size(S::HadamardSketch) = (S.d, S.m)

function Base.show(io::IO, S::HadamardSketch{T}) where {T}
    print(io, "HadamardSketch(", T, ", ", S.d, ", ", S.m, "; seed = ", S.seed, ")")
end

# Entry (r, c) of the Sylvester-order Walsh–Hadamard matrix: (-1)^popcount((r-1) & (c-1)).
_hadamard_sign(r::Int, c::Int) = isodd(count_ones((r - 1) & (c - 1)))

# Materialised from the entry formula, not through _fwht!, so that it is an independent
# reference for the transform-based products. O(dm).
function Base.Matrix(S::HadamardSketch{T}) where {T}
    v = T(inv(sqrt(real(T)(S.d))))
    M = Matrix{T}(undef, S.d, S.m)
    for c in 1:S.m, (i, r) in enumerate(S.rows)
        M[i, c] = xor(_hadamard_sign(r, c), S.negate[c]) ? -v : v
    end
    return M
end
