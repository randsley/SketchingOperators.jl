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

@inline function LinearAlgebra.mul!(B::AbstractVecOrMat, S::GaussianSketch{T}, A::AbstractVecOrMat{W},
                                    α::Number, β::Number) where {T,W}
    _check_left(B, S, A)
    T === W && return mul!(B, S.M, A, α, β)
    return _gaussian_left_mixed!(B, S, A, α, β, _gaussian_scratch(S, W))   # mul! allocates here
end

@inline function LinearAlgebra.mul!(B::AbstractMatrix, A::AbstractMatrix{W},
                                    Sa::AdjointSketch{T,<:GaussianSketch{T}}, α::Number, β::Number) where {T,W}
    S = Sa.parent
    _check_right(B, A, S)
    T === W && return mul!(B, A, adjoint(S.M), α, β)
    return _gaussian_right_mixed!(B, A, S, α, β, _gaussian_scratch(S, W))
end

# Mixed precision: the sketch is stored in T (say Float32: half the memory) and the data in a
# wider W. BLAS needs one type, so blocks of _GAUSSIAN_MIXED_COLS columns of M are converted
# into W scratch (d × block) and multiplied there; B accumulates block by block. Scratch at
# d = 200, Float64: 1.6 MB.
const _GAUSSIAN_MIXED_COLS = 1024

"""
    GaussianWorkspace{W}

Scratch memory for a [`GaussianSketch`](@ref) applied to data of a wider element type `W`
(mixed precision): a block of the sketch converted to `W`. Get one from
[`sketch_workspace`](@ref); same-type products need none.
"""
struct GaussianWorkspace{W}
    M::Matrix{W}
end

_gaussian_scratch(S::GaussianSketch, ::Type{W}) where {W} =
    Matrix{W}(undef, size(S, 1), min(_GAUSSIAN_MIXED_COLS, size(S, 2)))

_left_workspace(S::GaussianSketch{T}, ::Type{W}, n::Integer, ntasks::Int) where {T,W} =
    T === W ? NoWorkspace() : GaussianWorkspace{W}(_gaussian_scratch(S, W))
_right_workspace(S::GaussianSketch{T}, ::Type{W}, p::Integer, ntasks::Int) where {T,W} =
    _left_workspace(S, W, p, ntasks)

function _sketch_left!(B, S::GaussianSketch, A, ws::GaussianWorkspace{W}, α, β) where {W}
    _check_left(B, S, A)
    (eltype(A) === W && size(ws.M, 1) == size(S, 1)) || _workspace_mismatch(S, ws)
    return _gaussian_left_mixed!(B, S, A, α, β, ws.M)
end
function _sketch_right!(B, A, Sa::AdjointSketch{<:Any,<:GaussianSketch}, ws::GaussianWorkspace{W}, α, β) where {W}
    S = Sa.parent
    _check_right(B, A, S)
    (eltype(A) === W && size(ws.M, 1) == size(S, 1)) || _workspace_mismatch(S, ws)
    return _gaussian_right_mixed!(B, A, S, α, β, ws.M)
end
# Same-type products need no workspace; NoWorkspace with mixed types would have to allocate.
@inline function _sketch_left!(B, S::GaussianSketch, A, ::NoWorkspace, α, β)
    eltype(S) === eltype(A) || _check_left(B, S, A) === nothing &&
        throw(ArgumentError("mixed-precision sketching needs a workspace from sketch_workspace(S, A)"))
    return mul!(B, S, A, α, β)
end
@inline function _sketch_right!(B, A, Sa::AdjointSketch{<:Any,<:GaussianSketch}, ::NoWorkspace, α, β)
    eltype(Sa) === eltype(A) || _check_right(B, A, Sa.parent) === nothing &&
        throw(ArgumentError("mixed-precision sketching needs a workspace from sketch_workspace(A, S')"))
    return mul!(B, A, Sa, α, β)
end

function _gaussian_left_mixed!(B, S::GaussianSketch, A, α, β, Mw::Matrix)
    m, J = size(S, 2), size(Mw, 2)
    for j0 in 1:J:m
        js = j0:min(j0 + J - 1, m)
        Mb = view(Mw, :, 1:length(js))
        copyto!(Mb, view(S.M, :, js))
        mul!(B, Mb, A isa AbstractVector ? view(A, js) : view(A, js, :), α, j0 == 1 ? β : true)
    end
    return B
end

function _gaussian_right_mixed!(B, A, S::GaussianSketch, α, β, Mw::Matrix)
    m, J = size(S, 2), size(Mw, 2)
    for j0 in 1:J:m
        js = j0:min(j0 + J - 1, m)
        Mb = view(Mw, :, 1:length(js))
        copyto!(Mb, view(S.M, :, js))
        mul!(B, view(A, :, js), adjoint(Mb), α, j0 == 1 ? β : true)
    end
    return B
end
