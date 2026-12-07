# Roadmap

## v0.1
- [ ] `AbstractSketch` interface: `size`, `*`, `mul!`, left and right application, adjoint
- [ ] Dense Gaussian sketch
- [ ] Sparse sign sketch (SASO) with configurable nonzeros per column
- [ ] Reproducible generation from a seed (regenerate S instead of storing it)
- [ ] Tests: distributional checks, subspace-embedding distortion on known subspaces

## v0.2
- [ ] SRFT / SRHT
- [ ] Multithreaded application
- [ ] Benchmarks against dense GEMM sketching

## Later
- [ ] Package extensions for Metal.jl and CUDA.jl
- [ ] AppleAccelerate-backed paths on Apple Silicon
