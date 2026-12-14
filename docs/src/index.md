# SketchingOperators.jl

Random sketching operators (dense Gaussian and sparse sign; subsampled trigonometric transforms are planned) with fast application to vectors and matrices, as building blocks for randomised numerical linear algebra.

It plays the role for randomised numerical linear algebra in Julia that RandBLAS plays for RandLAPACK [Murray2023](@citet).

## Operators

| Operator | Storage | Cost of `S * A` (`A` is `m × n`) |
|:--|:--|:--|
| [`GaussianSketch`](@ref) | dense `d × m` | O(dmn), through BLAS |
| [`SparseSignSketch`](@ref) | `k` nonzeros per column | O(kmn) |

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

`S`, `A` and `B` must share one element type: `Float32`, `Float64`, complex and `BigFloat`
all work. The in-place `mul!` methods do not allocate.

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
