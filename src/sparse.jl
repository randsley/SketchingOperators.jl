# Sparse sign sketches (SASO / CountSketch-type), applied by loops over the nonzeros, never
# densified.
#
# Storage: every column has exactly k nonzeros, all ±1/√k, so S keeps only one Int32 per nonzero:
# the row, signed with the sign of the entry (rows[(j - 1)k + i] = ±r), plus the scale 1/√k once.
# No column pointers (column j owns entries (j - 1)k + 1 : jk). 4 bytes per nonzero instead of a
# SparseMatrixCSC's 16 (Int64 row, Float64 value): at d = 200, m = 10⁶, k = 8, 32 MB instead of
# 136 MB, and the products, which stream S, are memory-bound.

"""
    SparseSignSketch(T, d, m; k = min(8, d), seed)
    SparseSignSketch(d, m; k = min(8, d), seed)

Sparse sign sketch (SASO): a `d × m` matrix whose every column has exactly `k` nonzeros, in `k`
distinct uniformly random rows, each equal to `±1/√k` with independent random signs. So
E[SᴴS] = I. With `k = 1` it is CountSketch [Clarkson2013](@cite); `k > 1` gives OSNAP-type
embeddings that tolerate a smaller `d` [Nelson2013](@cite).

Requires `1 ≤ k ≤ d` and `d < 2³¹`. Building `S` costs O(km) (rows are drawn with Floyd's algorithm
[Bentley1987](@cite)), and sketching an `m × n` matrix costs O(kmn), never O(dmn). `T` defaults
to `Float64`. See [`AbstractSketch`](@ref) for the interface and the meaning of `seed`.
`SparseArrays.sparse(S)` gives `S` as a `SparseMatrixCSC`.

# Examples
```jldoctest
julia> S = SparseSignSketch(16, 1000; seed = 7)
SparseSignSketch(Float64, 16, 1000; k = 8, seed = 7)

julia> count(!iszero, Matrix(S)) == 8 * 1000
true

julia> size(S * ones(1000, 5))
(16, 5)
```
"""
struct SparseSignSketch{T} <: AbstractSketch{T}
    d::Int
    m::Int
    rows::Vector{Int32}   # ±row of each nonzero, column by column (see the top of this file)
    scale::T              # 1/√k
    k::Int
    seed::UInt64
end

# Columns and entries of the storage.
@inline _cols(S::SparseSignSketch, j) = ((j - 1) * S.k + 1):(j * S.k)
@inline function _entry(S::SparseSignSketch, p)
    q = @inbounds S.rows[p]
    return Int(abs(q)), ifelse(q > 0, S.scale, -S.scale)
end
_nnz(S::SparseSignSketch) = S.k * S.m

function SparseSignSketch(::Type{T}, d::Integer, m::Integer; k::Integer = min(8, d),
                          seed::Integer) where {T<:Number}
    _check_size(d, m)
    1 <= k <= d || throw(ArgumentError("need 1 ≤ k ≤ d = $d nonzeros per column; got k = $k"))
    d <= typemax(Int32) || throw(ArgumentError("need d < 2³¹ (rows are stored as Int32); got d = $d"))
    s = _check_seed(seed)
    d, m, k = Int(d), Int(m), Int(k)
    rows = Vector{Int32}(undef, k * m)
    _saso_fill!(rows, d, m, k, s, _ntasks(k * m))
    return SparseSignSketch{T}(d, m, rows, T(inv(sqrt(real(T)(k)))), k, s)
end

# Signed rows of every column: column j owns entries (j - 1)k + 1 : jk of `rows`.
# Block b of _GEN_BLOCK columns is generated from its own stream (see rng.jl), so blocks can be
# spread over `ntasks` tasks; the result does not depend on `ntasks`. Draws in the same order as
# the earlier SparseMatrixCSC storage did (rows by Floyd, sorted, then one sign per row), so the same
# seed gives the same sketch.
function _saso_fill!(rows::Vector{Int32}, d::Int, m::Int, k::Int, seed::UInt64, ntasks::Int)
    seeds = _block_seeds(seed, cld(m, _GEN_BLOCK))
    _foreach_chunk(eachindex(seeds), ntasks) do bs, _
        marked = falses(d)
        col = Vector{Int}(undef, k)
        for b in bs
            rng = Xoshiro(seeds[b])
            for j in _block_columns(b, m)
                _floyd_sample!(rng, col, d, marked)
                sort!(col)
                off = (j - 1) * k
                for i in 1:k
                    rows[off + i] = rand(rng, Bool) ? Int32(col[i]) : -Int32(col[i])
                end
            end
        end
    end
    return nothing
end

SparseSignSketch(d::Integer, m::Integer; k::Integer = min(8, d), seed::Integer) =
    SparseSignSketch(Float64, d, m; k, seed)

# Fill `out` with length(out) distinct uniform draws from 1:d in O(length(out)) time
# (Floyd's algorithm). `marked` is a length-d all-false scratch vector, left all false.
function _floyd_sample!(rng::AbstractRNG, out::AbstractVector{Int}, d::Int, marked::BitVector)
    k = length(out)
    for (i, t) in enumerate((d - k + 1):d)
        x = rand(rng, 1:t)
        if marked[x]
            x = t
        end
        marked[x] = true
        out[i] = x
    end
    for x in out
        marked[x] = false
    end
    return out
end

Base.size(S::SparseSignSketch) = (S.d, S.m)

function Base.Matrix(S::SparseSignSketch{T}) where {T}
    M = zeros(T, S.d, S.m)
    for j in 1:S.m, p in _cols(S, j)
        r, v = _entry(S, p)
        M[r, j] = v
    end
    return M
end

function SparseArrays.sparse(S::SparseSignSketch{T}) where {T}
    rowval, nzval = Vector{Int}(undef, _nnz(S)), Vector{T}(undef, _nnz(S))
    for p in eachindex(S.rows)
        rowval[p], nzval[p] = _entry(S, p)
    end
    return SparseMatrixCSC(S.d, S.m, collect(1:S.k:(_nnz(S) + 1)), rowval, nzval)
end

function Base.show(io::IO, S::SparseSignSketch{T}) where {T}
    d, m = size(S)
    print(io, "SparseSignSketch(", T, ", ", d, ", ", m, "; k = ", S.k, ", seed = ", S.seed, ")")
end

# ---------------------------------------------------------------------------------------------
# Left sketching: B = α S A + β B.
#
# Threading (see threads.jl): left products split the columns of A (and B) over tasks, right
# products the rows of A (and B), so each entry of B is accumulated by one task, in the same
# order as single-threaded.

@inline function LinearAlgebra.mul!(B::AbstractVecOrMat, S::SparseSignSketch, A::AbstractVecOrMat,
                                    α::Number, β::Number)
    _check_left(B, S, A)
    _scale!(B, β)
    _saso_left!(B, S, A, α, _ntasks(_saso_work(S, A)))
    return B
end

# Elementary operations of a product: one per nonzero of S per column of dense A (left) or per
# row of dense A (right); for sparse A, k per nonzero of A either way.
_saso_work(S::SparseSignSketch, A::AbstractVecOrMat) = _nnz(S) * size(A, 2)
_saso_work(S::SparseSignSketch, A::AbstractSparseMatrixCSC) = S.k * nnz(A)
_saso_work_right(S::SparseSignSketch, A::AbstractMatrix) = _nnz(S) * size(A, 1)
_saso_work_right(S::SparseSignSketch, A::AbstractSparseMatrixCSC) = S.k * nnz(A)

# Dense (or any indexable) A: O(kmn). Columns of A are taken in blocks of _SASO_BLOCK; each pass
# over S's nonzeros serves a whole block, so S (the largest object when m is large) is streamed
# n / _SASO_BLOCK times rather than n times. B's d × block slab stays in cache.
# At m = 10⁶, n = 100, d = 200 on an Apple M1 (1 thread) this took 0.36 s against 0.52 s
# for one pass per column; widths 16 and 32 were within 5 % of each other.
const _SASO_BLOCK = 16

function _saso_left!(B, S::SparseSignSketch, A::AbstractVecOrMat, α, ntasks::Int)
    n = size(A, 2)
    _foreach_chunk(1:cld(n, _SASO_BLOCK), ntasks) do blocks, _
        _saso_left_blocks!(B, S, A, α, blocks)
    end
    return B
end

function _saso_left_blocks!(B, S::SparseSignSketch, A, α, blocks)
    n = size(A, 2)
    @inbounds for blk in blocks
        c0 = (blk - 1) * _SASO_BLOCK + 1
        w = min(_SASO_BLOCK, n - c0 + 1)
        for j in axes(A, 1), p in _cols(S, j)
            r, v = _entry(S, p)
            v *= α
            for i in 0:(w - 1)
                B[r, c0 + i] += v * A[j, c0 + i]
            end
        end
    end
    return B
end

# Sparse A: only its nonzeros are touched. O(k nnz(A)).
function _saso_left!(B, S::SparseSignSketch, A::AbstractSparseMatrixCSC, α, ntasks::Int)
    rvA, nzA = rowvals(A), nonzeros(A)
    _foreach_chunk(axes(A, 2), ntasks) do cols, _
        @inbounds for c in cols, q in nzrange(A, c)
            j, a = rvA[q], nzA[q] * α
            for p in _cols(S, j)
                r, v = _entry(S, p)
                B[r, c] += v * a
            end
        end
    end
    return B
end

# ---------------------------------------------------------------------------------------------
# Right sketching: B = α A S' + β B, i.e. B[:, r] += α conj(S[r, j]) A[:, j].

#
# Two methods. Rows: tasks take ranges of rows of A and B; every task walks all of S. Column
# groups: the columns of S are cut into fixed groups of _SASO_GROUP; group g sums its part of
# A Sᴴ into its own p × d partial, and the partials are added to B in group order. Groups scale
# better when A has few rows (each task walks only its groups of S), but need G·p·d scratch.
# Measured on an Apple M1 at m = 10⁶, p = 100, d = 200 (16 groups, 2.5 MB of partials): rows
# 0.158 s at 1 thread, 0.100 s at 4; groups 0.156 s at 1, 0.044 s at 4, 0.035 s at 8.
#
# The method depends only on (m, p, d, T) and on A being dense, never on the thread count, so
# results are the same for any number of threads. The two methods add in different orders, so
# their results differ by rounding.
const _SASO_GROUP = 1 << 16
const _SASO_PARTIAL_BUDGET = 16 << 20   # bytes of partials

_saso_ngroups(m::Integer) = cld(m, _SASO_GROUP)

# Whether right sketching of a p-row dense A uses column groups.
function _saso_use_groups(S::SparseSignSketch, ::Type{W}, p::Integer) where {W}
    G = _saso_ngroups(size(S, 2))
    return G >= 2 && G * p * size(S, 1) * sizeof(W) <= _SASO_PARTIAL_BUDGET
end
_saso_partial_length(S::SparseSignSketch, p::Integer) = _saso_ngroups(size(S, 2)) * p * size(S, 1)

"""
    SparseSignWorkspace{T}

Scratch memory for right sketching `A * S'` with a [`SparseSignSketch`](@ref) when `A` has few
rows: one partial product per group of columns of `S`, so that tasks can work on separate groups.
Get one from [`sketch_workspace`](@ref)`(A, S')`; it serves later products with at most as many
rows of `A`. Right sketching of `A` with many rows needs no scratch.

For left sketching `S * A`, [`sketch_workspace`](@ref)`(S, A)` gives a workspace with a small
buffer per task (`16 × 4096 + 16 × d` elements), which [`sketch!`](@ref) uses for a faster kernel
than `mul!`'s. The two differ by rounding.
"""
struct SparseSignWorkspace{T}
    partials::Vector{T}
    p::Int                    # rows of A the partials were made for (0: none)
    at::Vector{Matrix{T}}     # per task: a block of A, transposed (_SASO_BLOCK × _SASO_ROWS)
    bt::Vector{Matrix{T}}     # per task: the block of B being summed, transposed (_SASO_BLOCK × d)
end

_right_workspace(S::SparseSignSketch, ::Type{W}, p::Integer, ntasks::Int) where {W} =
    _saso_use_groups(S, W, p) ?
        SparseSignWorkspace{W}(Vector{W}(undef, _saso_partial_length(S, p)), Int(p), Matrix{W}[], Matrix{W}[]) :
        NoWorkspace()

_left_workspace(S::SparseSignSketch, ::Type{W}, n::Integer, ntasks::Int) where {W} =
    SparseSignWorkspace{W}(W[], 0, [Matrix{W}(undef, _SASO_BLOCK, _SASO_ROWS) for _ in 1:ntasks],
                           [Matrix{W}(undef, _SASO_BLOCK, size(S, 1)) for _ in 1:ntasks])

@inline function LinearAlgebra.mul!(B::AbstractMatrix, A::AbstractMatrix,
                                    Sa::AdjointSketch{<:Any,<:SparseSignSketch}, α::Number, β::Number)
    S = Sa.parent
    _check_right(B, A, S)
    if !(A isa AbstractSparseMatrixCSC) && _saso_use_groups(S, eltype(A), size(A, 1))
        buf = Vector{eltype(B)}(undef, _saso_partial_length(S, size(A, 1)))   # mul! allocates here
        return _saso_right_groups!(B, A, S, α, β, buf, _ntasks(_saso_work_right(S, A)), _SASO_GROUP)
    end
    _scale!(B, β)
    _saso_right!(B, A, S, α, _ntasks(_saso_work_right(S, A)))
    return B
end

# sketch! with a SparseSignWorkspace: the partials come from the workspace.
function _sketch_right!(B, A, Sa::AdjointSketch{<:Any,<:SparseSignSketch}, ws::SparseSignWorkspace{T},
                        α, β) where {T}
    S = Sa.parent
    _check_right(B, A, S)
    if !(A isa AbstractSparseMatrixCSC) && _saso_use_groups(S, eltype(A), size(A, 1))
        eltype(A) === T && size(A, 1) <= ws.p && length(ws.partials) >= _saso_partial_length(S, size(A, 1)) ||
            throw(ArgumentError("workspace was made for at most $(ws.p) rows of A (or another " *
                                "sketch); got $(size(A, 1)): use sketch_workspace(A, S')"))
        return _saso_right_groups!(B, A, S, α, β, ws.partials, _ntasks(_saso_work_right(S, A)),
                                   _SASO_GROUP)
    end
    _scale!(B, β)
    _saso_right!(B, A, S, α, _ntasks(_saso_work_right(S, A)))
    return B
end

# Without a workspace, a product that needs partials would have to allocate them: refuse, as
# sketch! promises no arrays.
function _sketch_right!(B, A, Sa::AdjointSketch{<:Any,<:SparseSignSketch}, ws::NoWorkspace, α, β)
    S = Sa.parent
    if !(A isa AbstractSparseMatrixCSC) && _saso_use_groups(S, eltype(A), size(A, 1))
        throw(ArgumentError("right sketching with $S and $(size(A, 1)) rows needs a workspace " *
                            "from sketch_workspace(A, S')"))
    end
    return mul!(B, A, Sa, α, β)
end
# sketch! for left sketching: the transposed kernel when the workspace has per-task buffers for
# this d (a left workspace), else mul!.
function _sketch_left!(B, S::SparseSignSketch, A, ws::SparseSignWorkspace{T}, α, β) where {T}
    (A isa AbstractSparseMatrixCSC || isempty(ws.at) || size(ws.bt[1], 2) != size(S, 1) ||
     eltype(A) !== T) &&
        return mul!(B, S, A, α, β)
    _check_left(B, S, A)
    _scale!(B, β)
    nt = min(length(ws.at), _ntasks(_saso_work(S, A)))
    n = size(A, 2)
    _foreach_chunk(1:cld(n, _SASO_BLOCK), nt) do blocks, t
        _saso_left_transposed!(B, S, A, α, blocks, ws.at[t], ws.bt[t])
    end
    return B
end

# Transposed left kernel. For each block of _SASO_BLOCK columns of A: Bᵀ for the block is summed
# in bt (_SASO_BLOCK × d), from rows of A copied, _SASO_ROWS at a time, into at (transposed), so
# that the innermost loop runs over the block's columns with unit stride in both. Then
# B[:, block] += α btᵀ. Each entry of B is summed by one task in a fixed order (rows of A
# ascending), so the result does not depend on the thread count.
const _SASO_ROWS = 4096

function _saso_left_transposed!(B, S::SparseSignSketch, A, α, blocks, at::Matrix, bt::Matrix)
    m, n = size(A, 1), size(A, 2)
    d = size(B, 1)
    @inbounds for blk in blocks
        c0 = (blk - 1) * _SASO_BLOCK
        w = min(_SASO_BLOCK, n - c0)
        fill!(bt, zero(eltype(bt)))
        for j0 in 1:_SASO_ROWS:m
            h = min(_SASO_ROWS, m - j0 + 1)
            for jj in 1:h, i in 1:w
                at[i, jj] = A[j0 + jj - 1, c0 + i]
            end
            for jj in 1:h, p in _cols(S, j0 + jj - 1)
                r, v = _entry(S, p)
                if w == _SASO_BLOCK
                    @simd for i in 1:_SASO_BLOCK
                        bt[i, r] += v * at[i, jj]
                    end
                else
                    @simd for i in 1:w
                        bt[i, r] += v * at[i, jj]
                    end
                end
            end
        end
        for i in 1:w, r in 1:d
            B[r, c0 + i] += α * bt[i, r]
        end
    end
    return B
end

# Column groups of `J` columns (the public paths pass _SASO_GROUP; tests pass smaller groups).
# Group g's p × d partial is buf[(g - 1)pd + 1 : gpd], column-major. B = α Σ_g P_g + β B, the
# sum taken in group order for every entry.
function _saso_right_groups!(B, A::AbstractMatrix, S::SparseSignSketch, α, β, buf::Vector, ntasks::Int,
                             J::Int)
    p, d = size(B)
    m = size(S, 2)
    G = cld(m, J)
    pd = p * d
    _foreach_chunk(1:G, ntasks) do gs, _
        @inbounds for g in gs
            off = (g - 1) * pd
            fill!(view(buf, (off + 1):(off + pd)), zero(eltype(buf)))
            for j in ((g - 1) * J + 1):min(g * J, m), q in _cols(S, j)
                r, v = _entry(S, q)          # real entries: conj(v) == v
                base = off + (r - 1) * p
                @simd for i in 1:p
                    buf[base + i] += A[i, j] * v
                end
            end
        end
    end
    _foreach_chunk(1:pd, ntasks; align = _line_items(eltype(B))) do es, _
        @inbounds for e in es
            acc = buf[e]
            for g in 2:G
                acc += buf[(g - 1) * pd + e]
            end
            i, r = (e - 1) % p + 1, (e - 1) ÷ p + 1
            B[i, r] = iszero(β) ? α * acc : α * acc + β * B[i, r]
        end
    end
    return B
end

# Dense A: each nonzero of S adds a scaled column of A to a column of B (contiguous axpy). Tasks
# take row ranges of A and B, aligned to cache lines of B: neighbouring rows of one column of B
# share a line, and every nonzero of S writes to every row.
function _saso_right!(B, A::AbstractMatrix, S::SparseSignSketch, α, ntasks::Int)
    _foreach_chunk(axes(A, 1), ntasks; align = _line_items(eltype(B))) do rows, _
        @inbounds for j in 1:S.m, p in _cols(S, j)
            r, v = _entry(S, p)
            v = conj(v) * α
            for i in rows
                B[i, r] += A[i, j] * v
            end
        end
    end
    return B
end

# Sparse A: only the nonzeros of A's column j are added. Tasks take row ranges; each finds its
# rows among column j's sorted row indices by binary search.
function _saso_right!(B, A::AbstractSparseMatrixCSC, S::SparseSignSketch, α, ntasks::Int)
    rvA, nzA = rowvals(A), nonzeros(A)
    _foreach_chunk(axes(A, 1), ntasks; align = _line_items(eltype(B))) do rows, _
        @inbounds for j in 1:S.m
            rng = nzrange(A, j)
            q0 = _first_at_least(rvA, first(rows), first(rng), last(rng))
            for p in _cols(S, j)
                r, v = _entry(S, p)
                v = conj(v) * α
                q = q0
                while q <= last(rng) && rvA[q] <= last(rows)
                    B[rvA[q], r] += nzA[q] * v
                    q += 1
                end
            end
        end
    end
    return B
end
