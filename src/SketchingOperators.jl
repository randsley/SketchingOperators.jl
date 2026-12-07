"""
    SketchingOperators

Random sketching operators (dense Gaussian, sparse sign, and subsampled trigonometric transforms) with fast application to vectors and matrices, as building blocks for randomized numerical linear algebra.
"""
module SketchingOperators

include("types.jl")
include("gaussian.jl")
include("sparse.jl")
include("trig.jl")
include("rng.jl")

end # module
