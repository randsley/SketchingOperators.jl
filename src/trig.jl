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

Cache-blocked: the stages that stay inside chunks of `_fwht_chunk(T)` entries run chunk by chunk
(one pass over memory for all of them), and the rest run over the whole vector. Stages are fused
in pairs (radix 4), so each pass does two of them. Every entry goes through the same additions in
the same order as in the textbook one-stage-per-pass algorithm, so the result is bitwise the same.
"""
function _fwht!(x::AbstractVector)
    Base.require_one_based_indexing(x)
    n = length(x)
    _check_pow2(n)
    L = min(n, _fwht_chunk(eltype(x)))
    for lo in 0:L:(n - 1)
        _fwht_stages!(x, lo, L, 1)      # stages h = 1, 2, …, L/2 inside each chunk
    end
    _fwht_stages!(x, 0, n, L)           # stages h = L, 2L, …, n/2 over the whole vector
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

# Chunk length for the in-cache stages: 32 KiB of entries (a power of 2), well inside the L1 data
# cache of current CPUs. Measured on an Apple M1 at m̃ = 2²⁰, Float64: see the v0.2 plan, step 6.
_fwht_chunk(::Type{T}) where {T} = prevpow(2, max(1, 32768 ÷ max(1, sizeof(T))))

# Stages h₀, 2h₀, …, len/2 on x[lo+1 : lo+len], two at a time while possible.
@inline function _fwht_stages!(x, lo::Int, len::Int, h0::Int)
    h = h0
    while 4h <= len
        _fwht_radix4!(x, lo, len, h)
        h *= 4
    end
    h < len && _fwht_radix2!(x, lo, len, h)
    return x
end

# Stages h and 2h in one pass: per group of 4h entries, the butterflies of stage h on (a, b) and
# (c, e), then those of stage 2h on the results, exactly as two separate passes would do them.
@inline function _fwht_radix4!(x, lo::Int, len::Int, h::Int)
    @inbounds for i in lo:(4h):(lo + len - 1)
        @simd for j in (i + 1):(i + h)
            a, b, c, e = x[j], x[j + h], x[j + 2h], x[j + 3h]
            a1, b1, c1, e1 = a + b, a - b, c + e, c - e
            x[j] = a1 + c1
            x[j + h] = b1 + e1
            x[j + 2h] = a1 - c1
            x[j + 3h] = b1 - e1
        end
    end
    return x
end

@inline function _fwht_radix2!(x, lo::Int, len::Int, h::Int)
    @inbounds for i in lo:(2h):(lo + len - 1)
        @simd for j in (i + 1):(i + h)
            a, b = x[j], x[j + h]
            x[j] = a + b
            x[j + h] = a - b
        end
    end
    return x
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

"""
    HadamardWorkspace{T}

Scratch memory for products with a [`HadamardSketch`](@ref): an `m̃ × nb` matrix, which holds a
block of `nb` padded columns of `A` (or rows, for right sketching) while they are transformed.
Get one from [`sketch_workspace`](@ref): for left sketching `nb = 1` (`m̃` elements), for right
sketching `nb = min(16, p)` for `A` with `p` rows (at most `16 m̃` elements).

Left sketching transforms each column of `A` on its own, so wider blocks do not help it. Right
sketching copies rows of `A`, which are strided in memory; wider blocks read more of each cache
line. Measured on an Apple M1 at m = 10⁶, n = 100, d = 200 (Float64): left 0.264 s at every
width from 1 to 64; right 0.70, 0.52, 0.375, 0.36 s at widths 1, 2, 16, 32.
"""
struct HadamardWorkspace{T}
    X::Matrix{T}
end

_left_workspace(S::HadamardSketch{T}, n::Integer) where {T} =
    HadamardWorkspace{T}(Matrix{T}(undef, S.mpad, 1))
_right_workspace(S::HadamardSketch{T}, p::Integer) where {T} =
    HadamardWorkspace{T}(Matrix{T}(undef, S.mpad, clamp(Int(p), 1, 16)))

# A HadamardSketch needs scratch: NoWorkspace is a mistake here, not a request to allocate.
_sketch_left!(B, S::HadamardSketch, A, ws::NoWorkspace, α, β) = _workspace_mismatch(S, ws)
_sketch_right!(B, A, Sa::AdjointSketch{<:Any,<:HadamardSketch}, ws::NoWorkspace, α, β) =
    _workspace_mismatch(Sa.parent, ws)

# ---------------------------------------------------------------------------------------------
# Products. Every product works in blocks of nb = size(ws.X, 2) columns of A (left) or rows of
# A (right): copy the block into the scratch with the signs D applied and zero padding E,
# transform the columns of the scratch (H), and add the sampled rows R, scaled by α/√d, to B.
# Cost per column or row of A: m copies, m̃ log₂ m̃ additions, d gathers.

# mul! allocates the workspace on every call (documented; sketch! is the allocation-free path).
@inline function LinearAlgebra.mul!(B::AbstractVecOrMat, S::HadamardSketch, A::AbstractVecOrMat,
                                    α::Number, β::Number)
    _check_left(B, S, A)
    return _sketch_left!(B, S, A, sketch_workspace(S, A), α, β)
end

@inline function LinearAlgebra.mul!(B::AbstractMatrix, A::AbstractMatrix,
                                    Sa::AdjointSketch{<:Any,<:HadamardSketch}, α::Number, β::Number)
    _check_right(B, A, Sa.parent)
    return _sketch_right!(B, A, Sa, sketch_workspace(A, Sa), α, β)
end

function _check_workspace(S::HadamardSketch, ws::HadamardWorkspace)
    size(ws.X, 1) == S.mpad || throw(ArgumentError(
        "workspace has $(size(ws.X, 1)) rows but sketch needs m̃ = $(S.mpad); " *
        "get one from sketch_workspace(S, A)"))
    return nothing
end

# Scale applied to the gathered entries: α/√d.
_hadamard_scale(S::HadamardSketch{T}, α) where {T} = inv(sqrt(real(T)(S.d))) * α

function _sketch_left!(B, S::HadamardSketch{T}, A, ws::HadamardWorkspace{T}, α, β) where {T}
    _check_left(B, S, A)
    _check_workspace(S, ws)
    _scale!(B, β)
    X, v = ws.X, _hadamard_scale(S, α)
    nb, n = size(X, 2), size(A, 2)
    for c0 in 1:nb:n
        w = min(nb, n - c0 + 1)
        Xb = view(X, :, 1:w)
        _load_columns!(Xb, S, A, c0)
        _fwht!(Xb)
        _gather_left!(B, Xb, S, c0, v)
    end
    return B
end

function _sketch_right!(B, A, Sa::AdjointSketch{T,<:HadamardSketch{T}}, ws::HadamardWorkspace{T},
                        α, β) where {T}
    S = Sa.parent
    _check_right(B, A, S)
    _check_workspace(S, ws)
    _scale!(B, β)
    X, v = ws.X, _hadamard_scale(S, α)
    nb, p = size(X, 2), size(A, 1)
    for r0 in 1:nb:p
        w = min(nb, p - r0 + 1)
        Xb = view(X, :, 1:w)
        _load_rows!(Xb, S, A, r0)
        _fwht!(Xb)
        _gather_right!(B, Xb, S, r0, v)
    end
    return B
end

# Xb[:, i] = E D A[:, c0 + i - 1]: signs applied, zero padding below row m.
function _load_columns!(Xb, S::HadamardSketch, A::AbstractVecOrMat, c0)
    m, neg = S.m, S.negate
    @inbounds for i in axes(Xb, 2)
        c = c0 + i - 1
        for j in 1:m
            a = A[j, c]
            Xb[j, i] = neg[j] ? -a : a
        end
        for j in (m + 1):size(Xb, 1)
            Xb[j, i] = zero(eltype(Xb))
        end
    end
    return Xb
end

# Sparse A: zero the block, then scatter the nonzeros. O(m̃ w + nnz of the block's columns).
function _load_columns!(Xb, S::HadamardSketch, A::AbstractSparseMatrixCSC, c0)
    fill!(Xb, zero(eltype(Xb)))
    rv, nz, neg = rowvals(A), nonzeros(A), S.negate
    @inbounds for i in axes(Xb, 2), q in nzrange(A, c0 + i - 1)
        j, a = rv[q], nz[q]
        Xb[j, i] = neg[j] ? -a : a
    end
    return Xb
end

# Xb[:, i] = E D A[r0 + i - 1, :]ᵀ (no conjugation: S is real, so A Sᴴ = A Sᵀ). A transposing
# copy, tiled over _ROW_TILE columns of A at a time: the tile's w × _ROW_TILE entries of A stay in
# cache while each column of Xb is written contiguously. At m = 10⁶, w = 16, Float64 on an Apple
# M1 this took 24 ms per block against 61 ms untiled (tiles of 256–1024 within 5 %).
const _ROW_TILE = 256

function _load_rows!(Xb, S::HadamardSketch, A::AbstractMatrix, r0)
    m, neg, w = S.m, S.negate, size(Xb, 2)
    @inbounds for j0 in 1:_ROW_TILE:m
        j1 = min(j0 + _ROW_TILE - 1, m)
        for i in 1:w
            r = r0 + i - 1
            for j in j0:j1
                a = A[r, j]
                Xb[j, i] = neg[j] ? -a : a
            end
        end
    end
    @inbounds for i in 1:w, j in (m + 1):size(Xb, 1)
        Xb[j, i] = zero(eltype(Xb))
    end
    return Xb
end

# Sparse A: per column of A, find the block's rows among its sorted row indices by binary search.
# O(m̃ w + m log(nnz per column) + nnz of the block's rows) per block.
function _load_rows!(Xb, S::HadamardSketch, A::AbstractSparseMatrixCSC, r0)
    fill!(Xb, zero(eltype(Xb)))
    rv, nz, neg = rowvals(A), nonzeros(A), S.negate
    r1 = r0 + size(Xb, 2) - 1
    @inbounds for j in 1:S.m
        rng = nzrange(A, j)
        q = _first_at_least(rv, r0, first(rng), last(rng))
        while q <= last(rng) && rv[q] <= r1
            a = nz[q]
            Xb[j, rv[q] - r0 + 1] = neg[j] ? -a : a
            q += 1
        end
    end
    return Xb
end

# First index q in lo:hi with v[q] ≥ x (v sorted on lo:hi), or hi + 1 if none.
function _first_at_least(v, x, lo::Int, hi::Int)
    @inbounds while lo <= hi
        mid = (lo + hi) >>> 1
        if v[mid] < x
            lo = mid + 1
        else
            hi = mid - 1
        end
    end
    return lo
end

# B[k, c0 + i - 1] += v · Xb[rows[k], i].
function _gather_left!(B, Xb, S::HadamardSketch, c0, v)
    rows = S.rows
    @inbounds for i in axes(Xb, 2)
        c = c0 + i - 1
        for (k, r) in enumerate(rows)
            B[k, c] += Xb[r, i] * v
        end
    end
    return B
end

# B[r0 + i - 1, k] += v · Xb[rows[k], i]: the inner loop runs down a column of B.
function _gather_right!(B, Xb, S::HadamardSketch, r0, v)
    rows = S.rows
    @inbounds for (k, r) in enumerate(rows), i in axes(Xb, 2)
        B[r0 + i - 1, k] += Xb[r, i] * v
    end
    return B
end
