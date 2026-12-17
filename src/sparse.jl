# Sparse sign sketches (SASO / CountSketch-type), stored as SparseMatrixCSC and applied by
# loops over the nonzeros, never densified.

"""
    SparseSignSketch(T, d, m; k = min(8, d), seed)
    SparseSignSketch(d, m; k = min(8, d), seed)

Sparse sign sketch (SASO): a `d × m` matrix whose every column has exactly `k` nonzeros, in `k`
distinct uniformly random rows, each equal to `±1/√k` with independent random signs. So
E[SᴴS] = I. With `k = 1` it is CountSketch [Clarkson2013](@cite); `k > 1` gives OSNAP-type
embeddings that tolerate a smaller `d` [Nelson2013](@cite).

Requires `1 ≤ k ≤ d`. Building `S` costs O(km) (rows are drawn with Floyd's algorithm
[Bentley1987](@cite)), and sketching an `m × n` matrix costs O(kmn), never O(dmn). `T` defaults
to `Float64`. See [`AbstractSketch`](@ref) for the interface and the meaning of `seed`.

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
    S::SparseMatrixCSC{T,Int}
    k::Int
    seed::UInt64
end

function SparseSignSketch(::Type{T}, d::Integer, m::Integer; k::Integer = min(8, d),
                          seed::Integer) where {T<:Number}
    _check_size(d, m)
    1 <= k <= d || throw(ArgumentError("need 1 ≤ k ≤ d = $d nonzeros per column; got k = $k"))
    s = _check_seed(seed)
    d, m, k = Int(d), Int(m), Int(k)
    colptr = collect(1:k:(k * m + 1))
    rowval = Vector{Int}(undef, k * m)
    nzval = Vector{T}(undef, k * m)
    _saso_fill!(rowval, nzval, d, m, k, s, _ntasks(k * m))
    return SparseSignSketch{T}(SparseMatrixCSC(d, m, colptr, rowval, nzval), k, s)
end

# Rows and signs of every column: column j owns entries (j - 1)k + 1 : jk of rowval and nzval.
# Block b of _GEN_BLOCK columns is generated from its own stream (see rng.jl), so blocks can be
# spread over `ntasks` tasks; the result does not depend on `ntasks`.
function _saso_fill!(rowval::Vector{Int}, nzval::Vector{T}, d::Int, m::Int, k::Int, seed::UInt64,
                     ntasks::Int) where {T}
    seeds = _block_seeds(seed, cld(m, _GEN_BLOCK))
    v = T(inv(sqrt(real(T)(k))))
    _foreach_chunk(eachindex(seeds), ntasks) do bs, _
        marked = falses(d)
        for b in bs
            rng = Xoshiro(seeds[b])
            for j in _block_columns(b, m)
                rows = view(rowval, ((j - 1) * k + 1):(j * k))
                _floyd_sample!(rng, rows, d, marked)
                sort!(rows)
                for p in ((j - 1) * k + 1):(j * k)
                    nzval[p] = rand(rng, Bool) ? v : -v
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

Base.size(S::SparseSignSketch) = size(S.S)
Base.Matrix(S::SparseSignSketch) = Matrix(S.S)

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
    _saso_left!(B, S.S, A, α, _ntasks(_saso_work(S, A)))
    return B
end

# Elementary operations of a product: one per nonzero of S per column of dense A (left) or per
# row of dense A (right); for sparse A, k per nonzero of A either way.
_saso_work(S::SparseSignSketch, A::AbstractVecOrMat) = nnz(S.S) * size(A, 2)
_saso_work(S::SparseSignSketch, A::AbstractSparseMatrixCSC) = S.k * nnz(A)
_saso_work_right(S::SparseSignSketch, A::AbstractMatrix) = nnz(S.S) * size(A, 1)
_saso_work_right(S::SparseSignSketch, A::AbstractSparseMatrixCSC) = S.k * nnz(A)

# Dense (or any indexable) A: O(kmn). Columns of A are taken in blocks of _SASO_BLOCK; each pass
# over S's nonzeros serves a whole block, so S (the largest object when m is large) is streamed
# n / _SASO_BLOCK times rather than n times. B's d × block slab stays in cache.
# At m = 10⁶, n = 100, d = 200 on an Apple M1 (1 thread) this took 0.36 s against 0.52 s
# for one pass per column; widths 16 and 32 were within 5 % of each other.
const _SASO_BLOCK = 16

function _saso_left!(B, S::SparseMatrixCSC, A::AbstractVecOrMat, α, ntasks::Int)
    n = size(A, 2)
    _foreach_chunk(1:cld(n, _SASO_BLOCK), ntasks) do blocks, _
        _saso_left_blocks!(B, S, A, α, blocks)
    end
    return B
end

function _saso_left_blocks!(B, S::SparseMatrixCSC, A, α, blocks)
    rv, nz = rowvals(S), nonzeros(S)
    n = size(A, 2)
    @inbounds for blk in blocks
        c0 = (blk - 1) * _SASO_BLOCK + 1
        w = min(_SASO_BLOCK, n - c0 + 1)
        for j in axes(A, 1), p in nzrange(S, j)
            r, v = rv[p], nz[p] * α
            for i in 0:(w - 1)
                B[r, c0 + i] += v * A[j, c0 + i]
            end
        end
    end
    return B
end

# Sparse A: only its nonzeros are touched. O(k nnz(A)).
function _saso_left!(B, S::SparseMatrixCSC, A::AbstractSparseMatrixCSC, α, ntasks::Int)
    rv, nz = rowvals(S), nonzeros(S)
    rvA, nzA = rowvals(A), nonzeros(A)
    _foreach_chunk(axes(A, 2), ntasks) do cols, _
        @inbounds for c in cols, q in nzrange(A, c)
            j, a = rvA[q], nzA[q] * α
            for p in nzrange(S, j)
                B[rv[p], c] += nz[p] * a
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
function _saso_use_groups(S::SparseSignSketch{T}, p::Integer) where {T}
    G = _saso_ngroups(size(S, 2))
    return G >= 2 && G * p * size(S, 1) * sizeof(T) <= _SASO_PARTIAL_BUDGET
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

_right_workspace(S::SparseSignSketch{T}, p::Integer, ntasks::Int) where {T} =
    _saso_use_groups(S, p) ?
        SparseSignWorkspace{T}(Vector{T}(undef, _saso_partial_length(S, p)), Int(p), Matrix{T}[], Matrix{T}[]) :
        NoWorkspace()

_left_workspace(S::SparseSignSketch{T}, n::Integer, ntasks::Int) where {T} =
    SparseSignWorkspace{T}(T[], 0, [Matrix{T}(undef, _SASO_BLOCK, _SASO_ROWS) for _ in 1:ntasks],
                           [Matrix{T}(undef, _SASO_BLOCK, size(S, 1)) for _ in 1:ntasks])

@inline function LinearAlgebra.mul!(B::AbstractMatrix, A::AbstractMatrix,
                                    Sa::AdjointSketch{<:Any,<:SparseSignSketch}, α::Number, β::Number)
    S = Sa.parent
    _check_right(B, A, S)
    if !(A isa AbstractSparseMatrixCSC) && _saso_use_groups(S, size(A, 1))
        buf = Vector{eltype(B)}(undef, _saso_partial_length(S, size(A, 1)))   # mul! allocates here
        return _saso_right_groups!(B, A, S.S, α, β, buf, _ntasks(_saso_work_right(S, A)), _SASO_GROUP)
    end
    _scale!(B, β)
    _saso_right!(B, A, S.S, α, _ntasks(_saso_work_right(S, A)))
    return B
end

# sketch! with a SparseSignWorkspace: the partials come from the workspace.
function _sketch_right!(B, A, Sa::AdjointSketch{T,<:SparseSignSketch{T}}, ws::SparseSignWorkspace{T},
                        α, β) where {T}
    S = Sa.parent
    _check_right(B, A, S)
    if !(A isa AbstractSparseMatrixCSC) && _saso_use_groups(S, size(A, 1))
        size(A, 1) <= ws.p && length(ws.partials) >= _saso_partial_length(S, size(A, 1)) ||
            throw(ArgumentError("workspace was made for at most $(ws.p) rows of A (or another " *
                                "sketch); got $(size(A, 1)): use sketch_workspace(A, S')"))
        return _saso_right_groups!(B, A, S.S, α, β, ws.partials, _ntasks(_saso_work_right(S, A)),
                                   _SASO_GROUP)
    end
    _scale!(B, β)
    _saso_right!(B, A, S.S, α, _ntasks(_saso_work_right(S, A)))
    return B
end

# Without a workspace, a product that needs partials would have to allocate them: refuse, as
# sketch! promises no arrays.
function _sketch_right!(B, A, Sa::AdjointSketch{<:Any,<:SparseSignSketch}, ws::NoWorkspace, α, β)
    S = Sa.parent
    if !(A isa AbstractSparseMatrixCSC) && _saso_use_groups(S, size(A, 1))
        throw(ArgumentError("right sketching with $S and $(size(A, 1)) rows needs a workspace " *
                            "from sketch_workspace(A, S')"))
    end
    return mul!(B, A, Sa, α, β)
end
# sketch! for left sketching: the transposed kernel when the workspace has per-task buffers for
# this d (a left workspace), else mul!.
function _sketch_left!(B, S::SparseSignSketch{T}, A, ws::SparseSignWorkspace{T}, α, β) where {T}
    (A isa AbstractSparseMatrixCSC || isempty(ws.at) || size(ws.bt[1], 2) != size(S, 1)) &&
        return mul!(B, S, A, α, β)
    _check_left(B, S, A)
    _scale!(B, β)
    nt = min(length(ws.at), _ntasks(_saso_work(S, A)))
    n = size(A, 2)
    _foreach_chunk(1:cld(n, _SASO_BLOCK), nt) do blocks, t
        _saso_left_transposed!(B, S.S, A, α, blocks, ws.at[t], ws.bt[t])
    end
    return B
end

# Transposed left kernel. For each block of _SASO_BLOCK columns of A: Bᵀ for the block is summed
# in bt (_SASO_BLOCK × d), from rows of A copied, _SASO_ROWS at a time, into at (transposed), so
# that the innermost loop runs over the block's columns with unit stride in both. Then
# B[:, block] += α btᵀ. Each entry of B is summed by one task in a fixed order (rows of A
# ascending), so the result does not depend on the thread count.
const _SASO_ROWS = 4096

function _saso_left_transposed!(B, S::SparseMatrixCSC, A, α, blocks, at::Matrix, bt::Matrix)
    rv, nz = rowvals(S), nonzeros(S)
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
            for jj in 1:h, p in nzrange(S, j0 + jj - 1)
                r, v = rv[p], nz[p]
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
function _saso_right_groups!(B, A::AbstractMatrix, S::SparseMatrixCSC, α, β, buf::Vector, ntasks::Int,
                             J::Int)
    rv, nz = rowvals(S), nonzeros(S)
    p, d = size(B)
    m = size(S, 2)
    G = cld(m, J)
    pd = p * d
    _foreach_chunk(1:G, ntasks) do gs, _
        @inbounds for g in gs
            off = (g - 1) * pd
            fill!(view(buf, (off + 1):(off + pd)), zero(eltype(buf)))
            for j in ((g - 1) * J + 1):min(g * J, m), q in nzrange(S, j)
                base, v = off + (rv[q] - 1) * p, conj(nz[q])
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
function _saso_right!(B, A::AbstractMatrix, S::SparseMatrixCSC, α, ntasks::Int)
    rv, nz = rowvals(S), nonzeros(S)
    _foreach_chunk(axes(A, 1), ntasks; align = _line_items(eltype(B))) do rows, _
        @inbounds for j in axes(S, 2), p in nzrange(S, j)
            r, v = rv[p], conj(nz[p]) * α
            for i in rows
                B[i, r] += A[i, j] * v
            end
        end
    end
    return B
end

# Sparse A: only the nonzeros of A's column j are added. Tasks take row ranges; each finds its
# rows among column j's sorted row indices by binary search.
function _saso_right!(B, A::AbstractSparseMatrixCSC, S::SparseMatrixCSC, α, ntasks::Int)
    rv, nz = rowvals(S), nonzeros(S)
    rvA, nzA = rowvals(A), nonzeros(A)
    _foreach_chunk(axes(A, 1), ntasks; align = _line_items(eltype(B))) do rows, _
        @inbounds for j in axes(S, 2)
            rng = nzrange(A, j)
            q0 = _first_at_least(rvA, first(rows), first(rng), last(rng))
            for p in nzrange(S, j)
                r, v = rv[p], conj(nz[p]) * α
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
