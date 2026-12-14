"""
    SketchingOperators

Random sketching operators (dense Gaussian, sparse sign, and subsampled randomised Hadamard transform) with fast application to vectors and matrices, as building blocks for randomised numerical linear algebra.
"""
module SketchingOperators

using LinearAlgebra: LinearAlgebra, mul!, rmul!
using Random: Random, AbstractRNG, Xoshiro, randn!
using SparseArrays: SparseArrays, AbstractSparseMatrixCSC, SparseMatrixCSC, nonzeros, nzrange, rowvals

export AbstractSketch, AdjointSketch, GaussianSketch, HadamardSketch, SparseSignSketch
export sketch!, sketch_workspace

include("types.jl")
include("rng.jl")
include("gaussian.jl")
include("sparse.jl")
include("trig.jl")

end # module
