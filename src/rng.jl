# Random streams for sketch generation, so a sketch can be regenerated from (seed, dims).
#
# Since v0.2: per-block streams. A master `Xoshiro(seed)` draws one UInt64 per block of
# `_GEN_BLOCK` columns, and block b is generated from `Xoshiro(seed_b)`. The block size is a
# constant, never derived from the thread count, so the sketch is the same for any number of
# threads, and blocks can be generated in parallel. Julia does not promise stable streams across
# versions, so reproducibility holds within one Julia version. HadamardSketch still uses one
# sequential stream (`_sketch_rng`): its generation is O(m) and cheap.
#
# v0.1 used one sequential stream for every sketch, so v0.2 sketches differ from v0.1 sketches
# with the same seed (Gaussian and sparse sign).

# Columns per generation block.
const _GEN_BLOCK = 4096

"""
    _check_seed(seed) -> UInt64

Validate a user seed: any integer in `0:typemax(UInt64)`.
"""
function _check_seed(seed::Integer)
    0 <= seed <= typemax(UInt64) ||
        throw(ArgumentError("seed must be an integer in 0:typemax(UInt64); got $seed"))
    return UInt64(seed)
end

"""
    _sketch_rng(seed::UInt64) -> AbstractRNG

The random stream a sketch with this seed is generated from.
"""
_sketch_rng(seed::UInt64) = Xoshiro(seed)

"""
    _block_seeds(seed::UInt64, nblocks) -> Vector{UInt64}

Seeds of the per-block streams: `nblocks` draws from `Xoshiro(seed)`, in order.
"""
function _block_seeds(seed::UInt64, nblocks::Integer)
    rng = Xoshiro(seed)
    return [rand(rng, UInt64) for _ in 1:nblocks]
end

# Column range of generation block b (1-based) among m columns.
_block_columns(b::Integer, m::Integer) = ((b - 1) * _GEN_BLOCK + 1):min(b * _GEN_BLOCK, m)
