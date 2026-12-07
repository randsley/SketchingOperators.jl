"""
    SketchingOperators

Random sketching operators (dense Gaussian, sparse sign, and subsampled trigonometric transforms) with fast application to vectors and matrices, as building blocks for randomized numerical linear algebra.
"""
module SketchingOperators

using LinearAlgebra: LinearAlgebra, mul!, rmul!
using Random: Random, AbstractRNG, Xoshiro, randn!
using SparseArrays: SparseArrays, AbstractSparseMatrixCSC, SparseMatrixCSC, nonzeros, nzrange, rowvals

export AbstractSketch, AdjointSketch, GaussianSketch, SparseSignSketch

include("types.jl")
include("rng.jl")
include("gaussian.jl")
include("sparse.jl")
include("trig.jl")

end # module
