# SketchingOperators.jl

[![CI](https://github.com/randsley/SketchingOperators.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/randsley/SketchingOperators.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Dev docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://randsley.github.io/SketchingOperators.jl/dev/)

Random sketching operators (dense Gaussian and sparse sign; subsampled trigonometric transforms are planned) with fast application to vectors and matrices, as building blocks for randomised numerical linear algebra.

Operators:

- Dense Gaussian (`GaussianSketch`)
- Sparse sign, SASO (`SparseSignSketch`)
- Planned (v0.2): subsampled randomised Fourier and Hadamard transforms

This package plays the role that RandBLAS plays for RandLAPACK [(Murray et al., 2023)](https://arxiv.org/abs/2302.11474) and is the sketching layer for [SketchedFactorizations.jl](https://github.com/randsley/SketchedFactorizations.jl).

Status: early development, not yet registered.
