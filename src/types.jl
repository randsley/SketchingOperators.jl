# Abstract sketch interface: AbstractSketch, AdjointSketch, sizes, allocating `*` and argument checks.

"""
    AbstractSketch{T}

Supertype of random sketching operators: a `d × m` linear map `S` with element type `T`,
usually with `d ≪ m`. It is deliberately not an `AbstractMatrix`: some operators have no cheap
`getindex`, and generic matrix fallbacks would silently cost O(dm) per column.

# Interface

- `size(S)` returns `(d, m)`; `eltype(S)` returns `T`.
- Left sketching, for `A` with `m` rows: `S * A`, `mul!(B, S, A)` and
  `mul!(B, S, A, α, β)` (`B = α S A + β B`). `A` may be a vector.
- Right sketching, for `A` with `m` columns: `A * S'`, `mul!(B, A, S')` and
  `mul!(B, A, S', α, β)`. `S'` is an [`AdjointSketch`](@ref).
- `Matrix(S)` materialises `S` (for tests and small problems).
- Workspaces: [`sketch_workspace`](@ref) and [`sketch!`](@ref), the in-place products with
  preallocated scratch memory. `sketch!` allocates no arrays (see Threads). `mul!` allocates no
  arrays for `GaussianSketch`, nor for `SparseSignSketch` except right sketching of an `A` with
  few rows and `m > 2¹⁶` (partial sums, see [`SparseSignWorkspace`](@ref)); for `HadamardSketch`
  it allocates its scratch on every call. Use `sketch!` in loops.

`A` and `B` must share an element type `W`, and the sketch's `T` must be no wider:
`promote_type(T, W) == W`. So a `Float32` sketch can sketch `Float64` or `ComplexF64` data
(mixed precision: half the memory for a `GaussianSketch`; the sketch's entries are rounded to
`Float32`, which still gives a subspace embedding). Otherwise an `ArgumentError` is thrown.

# Construction

Every sketch type is built as `SketchType(T, d, m; seed)`, and `SketchType(d, m; seed)` uses
`T = Float64`. Other keywords have defaults, so generic code can take a sketch type and call
`sketch(T, d, m; seed)`. `seed` is an integer in `0:typemax(UInt64)`; to draw one from an
existing random number generator use `seed = rand(rng, UInt64)`.

The same `(T, d, m, seed)` and keywords give the same sketch, whatever the thread count, within
one Julia version (Julia does not promise stable random streams across versions).

Every sketch satisfies E[SᴴS] = I.

# Threads

Construction (Gaussian, sparse sign) and products (sparse sign, Hadamard) use Julia's threads
(`julia -t N`) when the job is large enough to pay for them; Gaussian products use BLAS threads,
set separately with `LinearAlgebra.BLAS.set_num_threads`. Sketches and products are bitwise the
same for every thread count. Threaded, a call allocates only the bookkeeping of the tasks it
spawns (a few hundred bytes per task; large Hadamard products spawn tasks for every column), never
arrays; single-threaded or below the threshold it allocates nothing. Cap the number of tasks with the `ntasks` keyword of
[`sketch_workspace`](@ref). Sketches are read-only after construction and can be shared between
tasks; a workspace cannot be used by two calls at once.
"""
abstract type AbstractSketch{T} end

Base.eltype(::Type{<:AbstractSketch{T}}) where {T} = T
Base.size(S::AbstractSketch, i::Integer) = i <= 2 ? size(S)[i] : 1

"""
    AdjointSketch{T,S<:AbstractSketch{T}}

The adjoint `S'` of a sketch, used for right sketching `A * S'`. Construct it with `S'` or
`adjoint(S)`; `(S')' === S`. Like [`AbstractSketch`](@ref) it is not an `AbstractMatrix`.

# Examples
```jldoctest
julia> S = GaussianSketch(4, 100; seed = 1);

julia> size(S')
(100, 4)

julia> size(ones(3, 100) * S')
(3, 4)
```
"""
struct AdjointSketch{T,S<:AbstractSketch{T}}
    parent::S
    AdjointSketch(S::AbstractSketch{T}) where {T} = new{T,typeof(S)}(S)
end

Base.adjoint(S::AbstractSketch) = AdjointSketch(S)
Base.adjoint(Sa::AdjointSketch) = Sa.parent
Base.parent(Sa::AdjointSketch) = Sa.parent
Base.eltype(::Type{<:AdjointSketch{T}}) where {T} = T
Base.size(Sa::AdjointSketch) = reverse(size(Sa.parent))
Base.size(Sa::AdjointSketch, i::Integer) = i <= 2 ? size(Sa)[i] : 1
Base.Matrix(Sa::AdjointSketch) = Matrix(adjoint(Matrix(Sa.parent)))

function Base.show(io::IO, Sa::AdjointSketch)
    show(io, Sa.parent)
    print(io, "'")
end

# ---------------------------------------------------------------------------------------------
# Argument checks

function _check_size(d::Integer, m::Integer)
    d >= 1 || throw(ArgumentError("sketch dimension d must be at least 1; got d = $d"))
    m >= 1 || throw(ArgumentError("input dimension m must be at least 1; got m = $m"))
    return nothing
end

# The data's element type W governs: input and output share it, and the sketch's T must promote
# to it (T no wider than W).
function _check_eltypes(B, S, A)
    T, W = eltype(S), eltype(A)
    (eltype(B) === W && promote_type(T, W) === W) || throw(ArgumentError(
        "input and output must share an element type that the sketch's promotes to; got " *
        "sketch $T, input $W, output $(eltype(B))"))
    return nothing
end

# B = S * A: S is d × m, A is m × n (or a length-m vector), B is d × n (or length d).
function _check_left(B, S, A)
    _check_eltypes(B, S, A)
    d, m = size(S)
    size(A, 1) == m ||
        throw(DimensionMismatch("sketch is $d × $m but input has $(size(A, 1)) rows"))
    (size(B, 1) == d && size(B, 2) == size(A, 2) && ndims(B) == ndims(A)) ||
        throw(DimensionMismatch("output has size $(size(B)); expected $(ndims(A) == 1 ? (d,) : (d, size(A, 2)))"))
    Base.require_one_based_indexing(B, A)
    return nothing
end

# B = A * S': S is d × m, A is p × m, B is p × d.
function _check_right(B, A, S)
    _check_eltypes(B, S, A)
    d, m = size(S)
    size(A, 2) == m ||
        throw(DimensionMismatch("sketch is $d × $m but input has $(size(A, 2)) columns"))
    size(B) == (size(A, 1), d) ||
        throw(DimensionMismatch("output has size $(size(B)); expected $((size(A, 1), d))"))
    Base.require_one_based_indexing(B, A)
    return nothing
end

# Output array for sketching A. Sketches are dense, so a sparse input gets a dense output.
_output(A::AbstractArray, ::Type{T}, dims::Dims) where {T} = similar(A, T, dims)
_output(::SparseArrays.AbstractSparseArray, ::Type{T}, dims::Dims) where {T} = Array{T}(undef, dims)

# B ← β B, with β = 0 overwriting (so NaN or uninitialised B is fine).
function _scale!(B, β::Number)
    if iszero(β)
        fill!(B, zero(eltype(B)))
    elseif !isone(β)
        rmul!(B, β)
    end
    return B
end

# ---------------------------------------------------------------------------------------------
# Generic allocating products and three-argument mul!
#
# The mul! wrappers in this package are @inline so that constant α and β reach LinearAlgebra's
# mul!: on Julia 1.10 it picks its kernel from their values, and a runtime α or β costs a small
# allocation per call.

function Base.:*(S::AbstractSketch, A::AbstractVector)
    _check_eltypes(A, S, A)
    return mul!(_output(A, eltype(A), (size(S, 1),)), S, A)
end

function Base.:*(S::AbstractSketch, A::AbstractMatrix)
    _check_eltypes(A, S, A)
    return mul!(_output(A, eltype(A), (size(S, 1), size(A, 2))), S, A)
end

function Base.:*(A::AbstractMatrix, Sa::AdjointSketch)
    _check_eltypes(A, Sa.parent, A)
    return mul!(_output(A, eltype(A), (size(A, 1), size(Sa, 2))), A, Sa)
end

@inline LinearAlgebra.mul!(B::AbstractVecOrMat, S::AbstractSketch, A::AbstractVecOrMat) =
    mul!(B, S, A, true, false)

@inline LinearAlgebra.mul!(B::AbstractMatrix, A::AbstractMatrix, Sa::AdjointSketch) =
    mul!(B, A, Sa, true, false)

# ---------------------------------------------------------------------------------------------
# Workspaces: scratch memory for sketches whose products need it, so that `sketch!` never
# allocates. One workspace serves any number of later products with the same sketch.

"""
    NoWorkspace()

The workspace of a product that needs no scratch memory (`GaussianSketch`; `SparseSignSketch`
right sketching of an `A` with many rows): [`sketch_workspace`](@ref) returns it, and
[`sketch!`](@ref) with it is `mul!`. Not exported; get it from `sketch_workspace`.
"""
struct NoWorkspace end

"""
    sketch_workspace(S, A; ntasks = Threads.nthreads())
    sketch_workspace(A, S'; ntasks = Threads.nthreads())

Scratch memory for [`sketch!`](@ref) with the sketch `S`: for left sketching `S * A` in the first
form, right sketching `A * S'` in the second. The shape of `A` and the direction only size the
workspace; it then serves any later product with `S`, left or right, whatever the size of `A`,
though a workspace made for one direction may be slower in the other (for `HadamardSketch`, a
left workspace holds one padded column and a right one up to 16, see [`HadamardWorkspace`](@ref)).
One exception: for right sketching with a `SparseSignSketch` and an `A` with few rows, the
workspace holds partial sums for at most as many rows as the `A` it was made for (see
[`SparseSignWorkspace`](@ref)).
Its element type is that of `A` (the data), which may be wider than `eltype(S)`.

`ntasks` caps the number of tasks that [`sketch!`](@ref) uses with this workspace (a sketch that
needs scratch memory keeps one buffer per task); `ntasks = 1` makes it single-threaded. Results do
not depend on it. A workspace must not be used by two calls at the same time.

Sketches that need no scratch memory return a `NoWorkspace()`, so generic code can always call
`sketch_workspace` and `sketch!`.

# Examples
```jldoctest
julia> S = SparseSignSketch(8, 100; seed = 1); A = ones(100, 3);

julia> ws = sketch_workspace(S, A);

julia> sketch!(zeros(8, 3), S, A, ws) == S * A
true
```
"""
sketch_workspace(S::AbstractSketch, A::AbstractVecOrMat; ntasks::Integer = Threads.nthreads()) =
    _left_workspace(S, eltype(A), size(A, 2), _check_ntasks(ntasks))
sketch_workspace(A::AbstractMatrix, Sa::AdjointSketch; ntasks::Integer = Threads.nthreads()) =
    _right_workspace(Sa.parent, eltype(A), size(A, 1), _check_ntasks(ntasks))

function _check_ntasks(ntasks::Integer)
    ntasks >= 1 || throw(ArgumentError("ntasks must be at least 1; got $ntasks"))
    return Int(ntasks)
end

# Workspace for a sketch, for left sketching of n columns or right sketching of p rows of data of
# element type W, with scratch for up to `ntasks` tasks. Sketches that need scratch memory
# override these.
_left_workspace(::AbstractSketch, ::Type, n::Integer, ntasks::Int) = NoWorkspace()
_right_workspace(::AbstractSketch, ::Type, p::Integer, ntasks::Int) = NoWorkspace()

"""
    sketch!(B, S, A, ws, α = true, β = false) -> B
    sketch!(B, A, S', ws, α = true, β = false) -> B

`B = α S A + β B` (left sketching) or `B = α A Sᴴ + β B` (right sketching), using the workspace
`ws` from [`sketch_workspace`](@ref) for scratch memory. Same meaning and argument checks as the
corresponding `mul!`, but allocates no arrays, also for sketches whose `mul!` must allocate
scratch (`HadamardSketch`): single-threaded it allocates nothing, threaded only the bookkeeping of
its tasks (see [`AbstractSketch`](@ref)). Uses at most as many tasks as the workspace was made
for. A workspace made for another sketch type, element type or input length throws an
`ArgumentError`.
"""
@inline sketch!(B::AbstractVecOrMat, S::AbstractSketch, A::AbstractVecOrMat, ws,
                α::Number = true, β::Number = false) = _sketch_left!(B, S, A, ws, α, β)

@inline sketch!(B::AbstractMatrix, A::AbstractMatrix, Sa::AdjointSketch, ws,
                α::Number = true, β::Number = false) = _sketch_right!(B, A, Sa, ws, α, β)

# A sketch with no scratch needs: sketch! is mul!. A sketch that needs scratch overrides these
# for its own workspace type and rejects NoWorkspace.
@inline _sketch_left!(B, S::AbstractSketch, A, ::NoWorkspace, α, β) = mul!(B, S, A, α, β)
@inline _sketch_right!(B, A, Sa::AdjointSketch, ::NoWorkspace, α, β) = mul!(B, A, Sa, α, β)

_sketch_left!(B, S::AbstractSketch, A, ws, α, β) = _workspace_mismatch(S, ws)
_sketch_right!(B, A, Sa::AdjointSketch, ws, α, β) = _workspace_mismatch(Sa.parent, ws)

_workspace_mismatch(S, ws) = throw(ArgumentError(
    "workspace of type $(typeof(ws)) does not fit sketch $S; get one from sketch_workspace(S, A)"))
