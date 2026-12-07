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
    rng = _sketch_rng(s)
    d, m, k = Int(d), Int(m), Int(k)
    colptr = collect(1:k:(k * m + 1))
    rowval = Vector{Int}(undef, k * m)
    nzval = Vector{T}(undef, k * m)
    v = T(inv(sqrt(real(T)(k))))
    marked = falses(d)
    for j in 1:m
        rows = view(rowval, ((j - 1) * k + 1):(j * k))
        _floyd_sample!(rng, rows, d, marked)
        sort!(rows)
        for p in ((j - 1) * k + 1):(j * k)
            nzval[p] = rand(rng, Bool) ? v : -v
        end
    end
    return SparseSignSketch{T}(SparseMatrixCSC(d, m, colptr, rowval, nzval), k, s)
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

@inline function LinearAlgebra.mul!(B::AbstractVecOrMat, S::SparseSignSketch, A::AbstractVecOrMat,
                                    α::Number, β::Number)
    _check_left(B, S, A)
    _scale!(B, β)
    _saso_left!(B, S.S, A, α)
    return B
end

# Dense (or any indexable) A: O(kmn). Columns of A are taken in blocks of _SASO_BLOCK; each pass
# over S's nonzeros serves a whole block, so S (the largest object when m is large) is streamed
# n / _SASO_BLOCK times rather than n times. B's d × block slab stays in cache.
# At m = 10⁶, n = 100, d = 200 on an Apple M1 (1 thread) this took 0.36 s against 0.52 s
# for one pass per column; widths 16 and 32 were within 5 % of each other.
const _SASO_BLOCK = 16

function _saso_left!(B, S::SparseMatrixCSC, A::AbstractVecOrMat, α)
    rv, nz = rowvals(S), nonzeros(S)
    n = size(A, 2)
    @inbounds for c0 in 1:_SASO_BLOCK:n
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
function _saso_left!(B, S::SparseMatrixCSC, A::AbstractSparseMatrixCSC, α)
    rv, nz = rowvals(S), nonzeros(S)
    rvA, nzA = rowvals(A), nonzeros(A)
    @inbounds for c in axes(A, 2), q in nzrange(A, c)
        j, a = rvA[q], nzA[q] * α
        for p in nzrange(S, j)
            B[rv[p], c] += nz[p] * a
        end
    end
    return B
end

# ---------------------------------------------------------------------------------------------
# Right sketching: B = α A S' + β B, i.e. B[:, r] += α conj(S[r, j]) A[:, j].

@inline function LinearAlgebra.mul!(B::AbstractMatrix, A::AbstractMatrix,
                                    Sa::AdjointSketch{<:Any,<:SparseSignSketch}, α::Number, β::Number)
    S = Sa.parent
    _check_right(B, A, S)
    _scale!(B, β)
    _saso_right!(B, A, S.S, α)
    return B
end

# Dense A: each nonzero of S adds a scaled column of A to a column of B (contiguous axpy).
function _saso_right!(B, A::AbstractMatrix, S::SparseMatrixCSC, α)
    rv, nz = rowvals(S), nonzeros(S)
    @inbounds for j in axes(S, 2), p in nzrange(S, j)
        r, v = rv[p], conj(nz[p]) * α
        for i in axes(A, 1)
            B[i, r] += A[i, j] * v
        end
    end
    return B
end

# Sparse A: only the nonzeros of A's column j are added.
function _saso_right!(B, A::AbstractSparseMatrixCSC, S::SparseMatrixCSC, α)
    rv, nz = rowvals(S), nonzeros(S)
    rvA, nzA = rowvals(A), nonzeros(A)
    @inbounds for j in axes(S, 2), p in nzrange(S, j)
        r, v = rv[p], conj(nz[p]) * α
        for t in nzrange(A, j)
            B[rvA[t], r] += nzA[t] * v
        end
    end
    return B
end
