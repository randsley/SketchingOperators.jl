# SketchingOperators.jl

Random sketching operators (dense Gaussian and sparse sign; subsampled trigonometric transforms are planned) with fast application to vectors and matrices, as building blocks for randomised numerical linear algebra.

It plays the role for randomised numerical linear algebra in Julia that RandBLAS plays for RandLAPACK [Murray2023](@citet).

## Operators

| Operator | Storage | Cost of `S * A` (`A` is `m × n`) |
|:--|:--|:--|
| [`GaussianSketch`](@ref) | dense `d × m` | O(dmn), through BLAS |
| [`SparseSignSketch`](@ref) | `k` nonzeros per column | O(kmn) |
| [`HadamardSketch`](@ref) (SRHT) | `m` signs, `m` positions, `d` row indices | O(n m̃ log m̃), independent of `d` |

[`HadamardSketch`](@ref) pads its input to `m̃ = nextpow(2, m)`, so its cost is up to twice
what `m` alone would suggest when `m` is just above a power of 2. It places the input entries at
random positions before the transform; this differs from the textbook SRHT, which fails on
inputs concentrated on a few coordinates (see its docstring).

Which operator is quickest depends on the sizes and the direction. On one machine (Apple M1,
single-threaded sketch code, `benchmark/acceptance_srht.jl`), at `m = 10⁶`, `n = 100`,
`d = 200`: left sketching took 0.32 s (SRHT), 0.36 s (sparse sign), 0.90 s (Gaussian, one BLAS
thread) and 0.32 s (Gaussian, four threads); right sketching 0.46, 0.16, 0.97 and 0.30 s.
The Gaussian cost grows with `d` and the others' do not: at `m = 2¹⁶`, `d = 5000`, left
sketching took 17 ms (SRHT), 82 ms (sparse sign) and 1.45 s (Gaussian, one thread). Memory at
`m = 10⁶`, `d = 200`: 4.3 MB (SRHT), 136 MB (sparse sign), 1.6 GB (Gaussian).

## Interface

Every operator is an [`AbstractSketch`](@ref): a `d × m` linear map, usually with `d ≪ m`. It
is not an `AbstractMatrix`, so it never falls back to slow element-by-element matrix code.

- **Construction.** `SketchType(T, d, m; seed)`, or `SketchType(d, m; seed)` for `Float64`.
  Other keywords have defaults, so code can take the sketch type as an argument and build it
  with `sketch(T, d, m; seed)`. With an existing random number generator, use
  `seed = rand(rng, UInt64)`.
- **Left sketching** (tall `A`, `m` rows): `S * A`, `mul!(B, S, A)`, `mul!(B, S, A, α, β)`.
  `A` may be a vector, a dense or sparse matrix, or an adjoint.
- **Right sketching** (wide `A`, `m` columns): `A * S'`, `mul!(B, A, S')`,
  `mul!(B, A, S', α, β)`. `S'` is an [`AdjointSketch`](@ref).
- **Materialisation.** `Matrix(S)`, for tests and small problems.
- **Workspaces.** `ws = sketch_workspace(S, A)` (or `sketch_workspace(A, S')`), then
  `sketch!(B, S, A, ws)`, `sketch!(B, A, S', ws)`, with optional `α, β` as for `mul!`. One
  workspace serves any later product with the same `S`. See [`sketch_workspace`](@ref).

`S`, `A` and `B` must share one element type: `Float32`, `Float64`, complex and `BigFloat`
all work.

`sketch!` never allocates. `mul!` does not allocate for [`GaussianSketch`](@ref) and
[`SparseSignSketch`](@ref), which need no scratch memory (their workspace is empty).
[`HadamardSketch`](@ref) needs scratch, `m̃ + m` elements for left sketching and up to
`m̃ + 16 m` for right sketching: its `mul!` allocates it on every call, so code that sketches repeatedly should make one workspace and call
`sketch!`:

```julia
ws = sketch_workspace(S, A)
for A in blocks
    sketch!(B, S, A, ws)
end
```

## Guarantees

- **Scaling.** E[SᴴS] = I for every operator.
- **Reproducibility.** The same `(T, d, m, seed)` and keywords give the same sketch, whatever
  the thread count, within one Julia version. Julia does not promise stable random streams
  across versions, so a sketch may differ between Julia releases.
- **Subspace embedding.** For an orthonormal `m × n` basis `U` and `d` a small multiple of `n`,
  the singular values of `S * U` concentrate near the interval 1 ± √(n/d).

```jldoctest
julia> using SketchingOperators, LinearAlgebra, Random

julia> S = SparseSignSketch(64, 4096; seed = 1);

julia> U = Matrix(qr(randn(Xoshiro(1), 4096, 16)).Q);

julia> σ = svdvals(S * U);

julia> 0.2 < minimum(σ) && maximum(σ) < 2
true
```
