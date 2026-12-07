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
    randn!(_sketch_rng(s), M)
    M .*= inv(sqrt(real(T)(d)))
    return GaussianSketch{T}(M, s)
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
