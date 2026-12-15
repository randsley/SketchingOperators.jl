# Dense Gaussian sketching operators.

"""
    GaussianSketch(T, d, m; seed)
    GaussianSketch(d, m; seed)

Dense Gaussian sketch: a `d × m` matrix with independent N(0, 1/d) entries (circularly
symmetric complex normal for complex `T`), so E[SᴴS] = I. It is stored explicitly and applied
through BLAS: sketching an `m × n` matrix costs O(dmn). `T` defaults to `Float64`.

Gaussian sketches are the classical choice for randomised range finding and subspace
embedding ([Halko2011](@cite)); they give the best distortion for a given `d`, at the highest
storage and application cost. See [`AbstractSketch`](@ref) for the interface and the meaning
of `seed`.

# Examples
```jldoctest
julia> S = GaussianSketch(Float32, 4, 100; seed = 1)
GaussianSketch(Float32, 4, 100; seed = 1)

julia> size(S * ones(Float32, 100, 3))
(4, 3)
```
"""
struct GaussianSketch{T} <: AbstractSketch{T}
    M::Matrix{T}
    seed::UInt64
end

function GaussianSketch(::Type{T}, d::Integer, m::Integer; seed::Integer) where {T<:Number}
    _check_size(d, m)
    s = _check_seed(seed)
    M = Matrix{T}(undef, d, m)
    _gaussian_fill!(M, s, _ntasks(d * m))
    return GaussianSketch{T}(M, s)
end

# Fill M with N(0, 1/d) entries, block b of _GEN_BLOCK columns from its own stream (see rng.jl).
# The blocks are independent, so they are spread over `ntasks` tasks; the result does not depend
# on `ntasks`.
function _gaussian_fill!(M::Matrix{T}, seed::UInt64, ntasks::Int) where {T}
    d, m = size(M)
    seeds = _block_seeds(seed, cld(m, _GEN_BLOCK))
    scale = inv(sqrt(real(T)(d)))
    _foreach_chunk(eachindex(seeds), ntasks) do bs, _
        for b in bs
            cols = _block_columns(b, m)
            _randn_block!(Xoshiro(seeds[b]), M, cols)
            view(M, :, cols) .*= scale
        end
    end
    return M
end

# randn! into the columns `cols` of M. A block of whole columns is contiguous; for bits types it is
# wrapped as an Array, because randn! has a bulk fast path for Arrays only (at d = 200, m = 10⁶ on
# an Apple M1: 0.30 s, against 0.82 s through a view). Each element type always takes the same
# path, so the values are reproducible.
function _randn_block!(rng::AbstractRNG, M::Matrix{T}, cols::UnitRange{Int}) where {T}
    if isbitstype(T)
        GC.@preserve M begin
            A = unsafe_wrap(Array, pointer(M, (first(cols) - 1) * size(M, 1) + 1),
                            (size(M, 1), length(cols)))
            randn!(rng, A)
        end
    else
        randn!(rng, view(M, :, cols))
    end
    return M
end

GaussianSketch(d::Integer, m::Integer; seed::Integer) = GaussianSketch(Float64, d, m; seed)

Base.size(S::GaussianSketch) = size(S.M)
Base.Matrix(S::GaussianSketch) = copy(S.M)

function Base.show(io::IO, S::GaussianSketch{T}) where {T}
    d, m = size(S)
    print(io, "GaussianSketch(", T, ", ", d, ", ", m, "; seed = ", S.seed, ")")
end

@inline function LinearAlgebra.mul!(B::AbstractVecOrMat, S::GaussianSketch, A::AbstractVecOrMat,
                                    α::Number, β::Number)
    _check_left(B, S, A)
    return mul!(B, S.M, A, α, β)
end

@inline function LinearAlgebra.mul!(B::AbstractMatrix, A::AbstractMatrix,
                                    Sa::AdjointSketch{<:Any,<:GaussianSketch}, α::Number, β::Number)
    _check_right(B, A, Sa.parent)
    return mul!(B, A, adjoint(Sa.parent.M), α, β)
end
