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

# The same transform, with up to `ntasks` tasks working on the one vector: the chunk stages are
# split over chunks, each whole-vector pass over its butterflies. Each butterfly is the same
# operation as in _fwht!(x), so the result is bitwise the same. Used when one transform vector per
# task would not fit in cache (see _cols_in_parallel).
function _fwht!(x::AbstractVector, ntasks::Int)
    ntasks <= 1 && return _fwht!(x)
    Base.require_one_based_indexing(x)
    n = length(x)
    _check_pow2(n)
    L = min(n, _fwht_chunk(eltype(x)))
    _foreach_chunk(1:(n ÷ L), ntasks) do cs, _
        for c in cs
            _fwht_stages!(x, (c - 1) * L, L, 1)
        end
    end
    h = L
    while h < n
        if 4h <= n
            _fwht_pass!(_fwht_radix4_part!, x, h, n ÷ 4, ntasks)
            h *= 4
        else
            _fwht_pass!(_fwht_radix2_part!, x, h, n ÷ 2, ntasks)
            h *= 2
        end
    end
    return x
end

# One whole-vector pass of nq butterflies at stride h, split over tasks. A separate function so
# that the closure captures h as an argument; capturing the loop variable above would box it.
function _fwht_pass!(part!::F, x, h::Int, nq::Int, ntasks::Int) where {F}
    _foreach_chunk(0:(nq - 1), ntasks; align = _line_items(eltype(x))) do qs, _
        part!(x, h, qs)
    end
    return x
end

# Butterflies qs of a radix-4 pass at stride h: butterfly q is offset j = q mod h in group
# g = q ÷ h, i.e. entries g·4h + j + 1 + {0, h, 2h, 3h}.
function _fwht_radix4_part!(x, h::Int, qs::UnitRange{Int})
    @inbounds for g in (first(qs) ÷ h):(last(qs) ÷ h)
        j0 = max(first(qs), g * h) - g * h
        j1 = min(last(qs), g * h + h - 1) - g * h
        base = g * 4h + 1
        @simd for j in (base + j0):(base + j1)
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

function _fwht_radix2_part!(x, h::Int, qs::UnitRange{Int})
    @inbounds for g in (first(qs) ÷ h):(last(qs) ÷ h)
        j0 = max(first(qs), g * h) - g * h
        j1 = min(last(qs), g * h + h - 1) - g * h
        base = g * 2h + 1
        @simd for j in (base + j0):(base + j1)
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

Subsampled randomised Hadamard transform (SRHT) with randomly placed inputs: the `d × m` sketch

    S = (1/√d) · R · H · P · D,

where `D` multiplies the input by independent random signs ±1, `P` places its `m` entries at
distinct uniformly random positions of a zero vector of length `m̃ = nextpow(2, m)`, `H` is the
unnormalised `m̃ × m̃` Walsh–Hadamard matrix (entries ±1, `H'H = m̃ I`), and `R` keeps `d` of the
`m̃` rows, chosen uniformly without replacement. Every entry of `S` is `±1/√d`, and
E[SᴴS] = I; the diagonal of SᴴS is exactly 1 for every draw.

The random signs spread out any input vector so that a few sampled rows see all of it, which is
what makes the subsampling safe [Ailon2009](@cite); the subspace-embedding analysis is that of
[Tropp2011](@cite) (see also [Boutsidis2013](@cite)). The Fourier variant (SRFT) is from
[Woolfe2008](@cite).

The random placement `P` is an addition to the textbook SRHT, which pads with zeros at the end
(`P` the identity embedding). The textbook operator fails on inputs concentrated on a few
coordinates: for the subspace spanned by the first `n` unit vectors, `S U` then has only `n`
distinct rows, and it is singular unless all of them are sampled (with `n = 32` and `d = 2n` this
happened for 99.6 % of seeds, at `d = 8n` for 0.7 %). With `P`, that subspace embeds as well as a
random one. `P` cannot weaken the guarantees: for each fixed `P`, `P D U` is just another
orthonormal basis, to which the analysis of [Tropp2011](@cite) applies.

Requires `1 ≤ d ≤ m̃` and `m ≤ 2³⁰`. `S` is stored as the `m` signs (bits), the `m` positions
(`Int32`) and the `d` sorted row indices: O(m + d) memory, about 4.1 MB at `m = 10⁶`, and
O(m̃ + d) time to build. Sketching an `m × n` matrix costs O(n m̃ log m̃) additions, whatever
`d`. `T` defaults to `Float64`. See [`AbstractSketch`](@ref) for the interface and the meaning
of `seed`.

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
    mpad::Int            # m̃ = nextpow(2, m)
    negate::BitVector    # length m: D[j] = -1 where negate[j]
    pos::Vector{Int32}   # length m, distinct, in 1:mpad: P puts input entry j at position pos[j]
    rows::Vector{Int}    # length d, sorted, distinct, in 1:mpad
    seed::UInt64
end

function HadamardSketch(::Type{T}, d::Integer, m::Integer; seed::Integer) where {T<:Number}
    _check_size(d, m)
    m <= _HADAMARD_MAX_M || throw(ArgumentError(
        "HadamardSketch supports m ≤ 2³⁰ = $_HADAMARD_MAX_M rows; got m = $m"))
    mpad = nextpow(2, Int(m))
    d <= mpad || throw(ArgumentError(
        "need d ≤ m̃ = nextpow(2, m) = $mpad rows to sample; got d = $d"))
    s = _check_seed(seed)
    rng = _sketch_rng(s)
    d, m = Int(d), Int(m)
    negate = Random.bitrand(rng, m)
    pos = _random_positions(rng, m, mpad)
    rows = _floyd_sample!(rng, Vector{Int}(undef, d), mpad, falses(mpad))
    sort!(rows)
    return HadamardSketch{T}(d, m, mpad, negate, pos, rows, s)
end

# Positions are stored as Int32, so m̃ = nextpow(2, m) ≤ 2³⁰ < typemax(Int32).
const _HADAMARD_MAX_M = 2^30

# m distinct uniformly random positions in 1:mpad, in random order (the first m entries of a
# uniformly random permutation): partial Fisher–Yates shuffle, O(mpad) time and memory.
function _random_positions(rng::AbstractRNG, m::Int, mpad::Int)
    p = collect(Int32(1):Int32(mpad))
    @inbounds for j in 1:m
        k = rand(rng, j:mpad)
        p[j], p[k] = p[k], p[j]
    end
    return resize!(p, m)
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
        M[i, c] = xor(_hadamard_sign(r, Int(S.pos[c])), S.negate[c]) ? -v : v
    end
    return M
end

"""
    HadamardWorkspace{T}

Scratch memory for products with a [`HadamardSketch`](@ref): for each task, a vector of length
`m̃` in which one padded column of `A` (or row, for right sketching) is placed and transformed; and
for right sketching an `m × nb` buffer for a block of `nb` rows of `A`, copied with the signs
applied. Get one from [`sketch_workspace`](@ref): for left sketching `nb = 1`, for right sketching
`nb = min(16, p)` for `A` with `p` rows; so `ntasks · m̃ + nb · m` elements of type `T` (at
`m = 10⁶`, Float64, 8 tasks, right sketching: 67 MB + 128 MB).

Right sketching copies rows of `A`, which are strided in memory; copying a block of rows at a
time reads more of each cache line. Each row is then placed at its random positions in a
transform vector (see [`HadamardSketch`](@ref)) and transformed on its own, so the random access
stays within one vector of `m̃` entries. Left sketching places each column of `A` directly.
"""
struct HadamardWorkspace{T}
    xs::Vector{Vector{T}}   # one length-m̃ vector per task: a padded column or row, transformed
    X::Matrix{T}            # m × nb: a block of rows of A, signs applied (right sketching)
end

_hadamard_xs(S::HadamardSketch, ::Type{W}, ntasks::Int) where {W} = [Vector{W}(undef, S.mpad) for _ in 1:ntasks]

_left_workspace(S::HadamardSketch, ::Type{W}, n::Integer, ntasks::Int) where {W} =
    HadamardWorkspace{W}(_hadamard_xs(S, W, ntasks), Matrix{W}(undef, S.m, 1))
_right_workspace(S::HadamardSketch, ::Type{W}, p::Integer, ntasks::Int) where {W} =
    HadamardWorkspace{W}(_hadamard_xs(S, W, ntasks), Matrix{W}(undef, S.m, clamp(Int(p), 1, 16)))

# A HadamardSketch needs scratch: NoWorkspace is a mistake here, not a request to allocate.
_sketch_left!(B, S::HadamardSketch, A, ws::NoWorkspace, α, β) = _workspace_mismatch(S, ws)
_sketch_right!(B, A, Sa::AdjointSketch{<:Any,<:HadamardSketch}, ws::NoWorkspace, α, β) =
    _workspace_mismatch(Sa.parent, ws)

# ---------------------------------------------------------------------------------------------
# Products. For each column of A (left) or row of A (right): place it in x with the signs D at
# the positions P (zeros elsewhere), transform x (H), and add the sampled entries R, scaled by
# α/√d, to B. Cost per column or row: m placements, m̃ log₂ m̃ additions, d gathers.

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
    (!isempty(ws.xs) && all(x -> length(x) == S.mpad, ws.xs) && size(ws.X, 1) == S.m &&
     size(ws.X, 2) >= 1) ||
        throw(ArgumentError("workspace is for another sketch size; get one from " *
                            "sketch_workspace(S, A)"))
    return nothing
end

# Scale applied to the gathered entries: α/√d.
_hadamard_scale(S::HadamardSketch{T}, α) where {T} = inv(sqrt(real(T)(S.d))) * α

# Work of one transform, in elementary operations, for _ntasks.
_hadamard_work(S::HadamardSketch) = S.mpad * max(1, trailing_zeros(S.mpad))

# Left: tasks take ranges of columns of A, each with its own transform vector.
function _sketch_left!(B, S::HadamardSketch, A, ws::HadamardWorkspace{W}, α, β) where {W}
    _check_left(B, S, A)
    eltype(A) === W || _workspace_mismatch(S, ws)
    _check_workspace(S, ws)
    nt = min(length(ws.xs), _ntasks(_hadamard_work(S) * size(A, 2)))
    return _hadamard_left!(B, S, A, ws, α, β, nt)
end

# Two ways to use several tasks: each task transforms its own columns (rows), with its own vector
# x; or all tasks share one transform at a time. The first has no synchronisation but needs
# ntasks vectors of m̃ entries in cache at once: at m̃ = 2¹⁸ (2 MB) on an Apple M1, 4 tasks gave
# 3.6× on the left product, at m̃ = 2²⁰ (8 MB) none (4 × 8 MB overflows the 12 MB L2 the
# performance cores share). Both give bitwise the same result.
const _HADAMARD_CACHE_BUDGET = 8 << 20   # bytes

# W: the data's element type, that of the transform vectors.
_cols_in_parallel(S::HadamardSketch, ::Type{W}, ntasks::Int) where {W} =
    ntasks * S.mpad * sizeof(W) <= _HADAMARD_CACHE_BUDGET

function _hadamard_left!(B, S::HadamardSketch, A, ws::HadamardWorkspace, α, β, ntasks::Int)
    _scale!(B, β)
    v = _hadamard_scale(S, α)
    if ntasks == 1 || _cols_in_parallel(S, eltype(B), ntasks)
        _foreach_chunk(axes(A, 2), ntasks) do cols, t
            xt = ws.xs[t]      # not `x`: that name is local to the function too, and would be shared
            for c in cols
                _place_column!(xt, S, A, c)
                _fwht!(xt)
                _gather!(B, c, xt, S, v, Val(:left))
            end
        end
    else
        x = ws.xs[1]
        for c in axes(A, 2)
            _place_column!(x, S, A, c, ntasks)
            _fwht!(x, ntasks)
            _gather!(B, c, x, S, v, Val(:left))
        end
    end
    return B
end

# Right: per block of rows of A, tasks first copy ranges of columns of A into the shared buffer,
# then transform ranges of the block's rows, each with its own transform vector.
function _sketch_right!(B, A, Sa::AdjointSketch{<:Any,<:HadamardSketch}, ws::HadamardWorkspace{W},
                        α, β) where {W}
    S = Sa.parent
    _check_right(B, A, S)
    eltype(A) === W || _workspace_mismatch(S, ws)
    _check_workspace(S, ws)
    nt = min(length(ws.xs), _ntasks(_hadamard_work(S) * size(A, 1)))
    return _hadamard_right!(B, A, S, ws, α, β, nt)
end

function _hadamard_right!(B, A, S::HadamardSketch, ws::HadamardWorkspace, α, β, ntasks::Int)
    _scale!(B, β)
    X, v = ws.X, _hadamard_scale(S, α)
    nb, p = size(X, 2), size(A, 1)
    for r0 in 1:nb:p
        w = min(nb, p - r0 + 1)
        _foreach_chunk(1:S.m, ntasks; align = _ROW_TILE) do js, _
            _copy_rows!(X, S, A, r0, w, js)
        end
        if ntasks == 1 || _cols_in_parallel(S, eltype(B), ntasks)
            _foreach_chunk(1:w, ntasks) do is, t
                xt = ws.xs[t]  # not `x`: that name is local to the function too, and would be shared
                for i in is
                    _place!(xt, S, view(X, :, i))
                    _fwht!(xt)
                    _gather!(B, r0 + i - 1, xt, S, v, Val(:right))
                end
            end
        else
            x = ws.xs[1]
            for i in 1:w
                _place!(x, S, view(X, :, i), ntasks)
                _fwht!(x, ntasks)
                _gather!(B, r0 + i - 1, x, S, v, Val(:right))
            end
        end
    end
    return B
end

# Positions not hit by P must be zero; when m = m̃, P hits every position.
_zero_unless_full!(x, S::HadamardSketch) = S.m < S.mpad ? fill!(x, zero(eltype(x))) : x

# x = P a for a vector a of length m whose signs are already applied. The writes are random access
# into x; at m̃ = 2²⁰ (8 MB, inside the L2 cache of an Apple M1) a placement took about 1 ms
# against 0.5 ms for a contiguous copy.
function _place!(x, S::HadamardSketch, a)
    _zero_unless_full!(x, S)
    pos = S.pos
    @inbounds for j in 1:S.m
        x[pos[j]] = a[j]
    end
    return x
end

# Placement with several tasks: zero x by ranges, then scatter by ranges of the input. The
# positions are distinct, so tasks never write the same entry.
function _place!(x, S::HadamardSketch, a, ntasks::Int)
    if S.m < S.mpad
        _foreach_chunk(eachindex(x), ntasks; align = _line_items(eltype(x))) do is, _
            fill!(view(x, is), zero(eltype(x)))
        end
    end
    pos = S.pos
    _foreach_chunk(1:S.m, ntasks) do js, _
        @inbounds for j in js
            x[pos[j]] = a[j]
        end
    end
    return x
end

function _place_column!(x, S::HadamardSketch, A::AbstractVecOrMat, c, ntasks::Int)
    if S.m < S.mpad
        _foreach_chunk(eachindex(x), ntasks; align = _line_items(eltype(x))) do is, _
            fill!(view(x, is), zero(eltype(x)))
        end
    end
    neg, pos = S.negate, S.pos
    _foreach_chunk(1:S.m, ntasks) do js, _
        @inbounds for j in js
            a = A[j, c]
            x[pos[j]] = neg[j] ? -a : a
        end
    end
    return x
end

# Sparse A: few entries; placing them is cheap next to the transform.
_place_column!(x, S::HadamardSketch, A::AbstractSparseMatrixCSC, c, ntasks::Int) =
    _place_column!(x, S, A, c)

# x = P D A[:, c].
function _place_column!(x, S::HadamardSketch, A::AbstractVecOrMat, c)
    _zero_unless_full!(x, S)
    neg, pos = S.negate, S.pos
    @inbounds for j in 1:S.m
        a = A[j, c]
        x[pos[j]] = neg[j] ? -a : a
    end
    return x
end

# Sparse A: zero x, then place the nonzeros of column c. O(m̃ + nnz of the column).
function _place_column!(x, S::HadamardSketch, A::AbstractSparseMatrixCSC, c)
    fill!(x, zero(eltype(x)))
    rv, nz, neg, pos = rowvals(A), nonzeros(A), S.negate, S.pos
    @inbounds for q in nzrange(A, c)
        j, a = rv[q], nz[q]
        x[pos[j]] = neg[j] ? -a : a
    end
    return x
end

# X[:, i] = D A[r0 + i - 1, :]ᵀ for i in 1:w (no conjugation: S is real, so A Sᴴ = A Sᵀ). A
# transposing copy, tiled over _ROW_TILE columns of A at a time: the tile's w × _ROW_TILE entries
# of A stay in cache while each column of X is written contiguously. At m = 10⁶, w = 16, Float64
# on an Apple M1 a tiled copy took 24 ms per block against 61 ms untiled (tiles 256–1024 within
# 5 %).
const _ROW_TILE = 256

function _copy_rows!(X, S::HadamardSketch, A::AbstractMatrix, r0, w, js::UnitRange{Int})
    neg = S.negate
    @inbounds for j0 in first(js):_ROW_TILE:last(js)
        j1 = min(j0 + _ROW_TILE - 1, last(js))
        for i in 1:w
            r = r0 + i - 1
            for j in j0:j1
                a = A[r, j]
                X[j, i] = neg[j] ? -a : a
            end
        end
    end
    return X
end

# Sparse A: zero the block's rows js, then per column j of A find the block's rows among its
# sorted row indices by binary search. O(|js| w + |js| log(nnz per column) + nnz found).
function _copy_rows!(X, S::HadamardSketch, A::AbstractSparseMatrixCSC, r0, w, js::UnitRange{Int})
    fill!(view(X, js, 1:w), zero(eltype(X)))
    rv, nz, neg = rowvals(A), nonzeros(A), S.negate
    r1 = r0 + w - 1
    @inbounds for j in js
        rng = nzrange(A, j)
        q = _first_at_least(rv, r0, first(rng), last(rng))
        while q <= last(rng) && rv[q] <= r1
            a = nz[q]
            X[j, rv[q] - r0 + 1] = neg[j] ? -a : a
            q += 1
        end
    end
    return X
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

# Left: B[k, c] += v · x[rows[k]]. Right: B[r, k] += v · x[rows[k]].
function _gather!(B, c, x, S::HadamardSketch, v, ::Val{:left})
    @inbounds for (k, r) in enumerate(S.rows)
        B[k, c] += x[r] * v
    end
    return B
end

function _gather!(B, r, x, S::HadamardSketch, v, ::Val{:right})
    @inbounds for (k, q) in enumerate(S.rows)
        B[r, k] += x[q] * v
    end
    return B
end
