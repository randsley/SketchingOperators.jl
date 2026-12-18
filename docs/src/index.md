# SketchingOperators.jl

Random sketching operators (dense Gaussian, sparse sign, and subsampled randomised Hadamard transform) with fast application to vectors and matrices, as building blocks for randomised numerical linear algebra.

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
`m = 10⁶`, `d = 200`: 4.3 MB (SRHT), 32 MB (sparse sign; 136 MB before sign-only storage), 1.6 GB (Gaussian).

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

`sketch!` allocates no arrays. `mul!` allocates no arrays for [`GaussianSketch`](@ref), nor
for [`SparseSignSketch`](@ref) except in one case: right sketching `A * S'` with `m > 2¹⁶` and an
`A` with few rows sums partial products of groups of columns of `S`, so that threads can share
the work, and `mul!` allocates them (at most 16 MB; see [`SparseSignWorkspace`](@ref SketchingOperators.SparseSignWorkspace)).
For left sketching, `sketch!` with a [`SparseSignSketch`](@ref) workspace runs a faster kernel
than `mul!` (a small buffer per task; at `m = 10⁶`, `n = 100`, `d = 200` on an Apple M1,
0.205 s against 0.355 s on one thread, 0.069 s against 0.118 s on four).
[`HadamardSketch`](@ref) needs scratch, `m̃` elements per task plus `m` for left sketching or up
to `16 m` for right sketching: its `mul!` allocates it on every call, so code that sketches
repeatedly should make one workspace and call `sketch!`:

```julia
ws = sketch_workspace(S, A)
for A in blocks
    sketch!(B, S, A, ws)
end
```

## Against dense GEMM

Each sketch applied with `sketch!`, against the same sketch materialised with `Matrix(S)` and
applied by BLAS (`benchmark/compare_gemm.jl`). Left sketching, `n = 100`, `d = 200`, `Float64`,
Apple M1, Julia 1.13, Julia and BLAS threads equal. The GEMM times leave out building
`Matrix(S)` (`d m` entries: 1.6 GB at `m = 10⁶`).

| `m = 10⁶` | 1 thread | GEMM | speed-up | 4 threads | GEMM | speed-up |
|:--|--:|--:|--:|--:|--:|--:|
| Gaussian | 0.88 s | 0.885 s | 1.0× | 0.319 s | 0.324 s | 1.0× |
| Sparse sign | 0.206 s | 0.886 s | 4.3× | 0.0673 s | 0.321 s | 4.8× |
| Hadamard | 0.31 s | 0.885 s | 2.9× | 0.121 s | 0.318 s | 2.6× |

At `m = 10⁵` the speed-ups are 4.3× (1 thread) and 4.7× (4 threads) for sparse sign, 2.7× and
3.6× for Hadamard. The Gaussian sketch is dense GEMM, so its ratio is 1; it differs in needing no `Matrix(S)`
to be built separately.

## Mixed precision

A sketch may have a narrower element type than the data: a `Float32` sketch applied to `Float64`
or `ComplexF64` data gives a `Float64` or `ComplexF64` result, computed in the data's type. The
sketch's entries are rounded to `Float32`, which keeps the subspace embedding (tested over 50
seeds). The saving is memory: a `Float32` [`GaussianSketch`](@ref) takes half the space (at
`m = 10⁶`, `d = 200`: 762 MiB instead of 1525 MiB) and costs the same time (0.91 s against
0.90 s for `n = 100` on one M1 core: blocks of the sketch are converted to `Float64` for BLAS).
Its `mul!` allocates that block (`d × 1024`), so use `sketch!` with a workspace in loops. Sparse
sign and Hadamard sketches store only signs and positions, so their element type barely matters;
they accept wider data all the same. A sketch wider than the data, or output and input of
different types, throws an `ArgumentError`.

## Threads

Start Julia with several threads (`julia -t 4`) and construction (Gaussian, sparse sign) and
products (sparse sign, Hadamard) use them when the job is large enough to pay for them. Gaussian
products go through BLAS, whose threads are a separate setting
(`LinearAlgebra.BLAS.set_num_threads`).

- **Same results.** Sketches and products are bitwise the same for every number of threads: the
  work is divided so that each output entry is computed by one task, in the same order.
- **Allocation.** Threaded, a call allocates only the bookkeeping of the tasks it spawns (a few
  hundred bytes each; Hadamard products too large for one transform vector per task spawn tasks
  for every column), never arrays; single-threaded, or below the size threshold, it allocates
  nothing.
- **Control.** `sketch_workspace(S, A; ntasks = 4)` caps the tasks for products through that
  workspace; `ntasks = 1` makes them single-threaded.
- **Sharing.** A sketch is read-only after construction and can be used by several tasks at once;
  a workspace cannot.
- **Hybrid processors.** On processors with performance and efficiency cores, threads beyond the
  performance cores can make large Hadamard products slower: on an Apple M1 (4 + 4 cores) at
  `m = 10⁶`, 8 threads were slower than 4. Cap `ntasks` at the number of performance cores.

Sparse sign left sketching divides the columns of `A` in blocks of 16, so it uses at most
`⌈n/16⌉` tasks.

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
