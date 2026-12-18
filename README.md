# SketchingOperators.jl

[![CI](https://github.com/randsley/SketchingOperators.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/randsley/SketchingOperators.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Dev docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://randsley.github.io/SketchingOperators.jl/dev/)

Random sketching operators (dense Gaussian, sparse sign, and subsampled randomised Hadamard transform) with fast application to vectors and matrices, as building blocks for randomised numerical linear algebra.

Operators:

- Dense Gaussian (`GaussianSketch`)
- Sparse sign, SASO (`SparseSignSketch`)
- Subsampled randomised Hadamard transform, SRHT (`HadamardSketch`, from v0.2)
- Possibly later, if there is a need: subsampled randomised Fourier transform (SRFT), as an optional FFTW extension

Features:

- Multithreaded construction and products (start Julia with `-t N`); results are bitwise identical for any thread count.
- Preallocated workspaces: `ws = sketch_workspace(S, A)`, then `sketch!(B, S, A, ws)` sketches without allocating arrays.
- Mixed precision: a `Float32` sketch on `Float64` or complex data.

This package plays the role that RandBLAS plays for RandLAPACK [(Murray et al., 2023)](https://arxiv.org/abs/2302.11474) and is the sketching layer for [SketchedFactorizations.jl](https://github.com/randsley/SketchedFactorizations.jl).

Status: early development. Registered in the General registry: `] add SketchingOperators`.
