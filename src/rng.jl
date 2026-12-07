# Random streams for sketch generation, so a sketch can be regenerated from (seed, dims).
#
# v0.1: one Xoshiro stream per sketch, consumed sequentially. Generation is sequential, so the
# result does not depend on the thread count. Julia does not promise stable streams across
# versions, so reproducibility holds within one Julia version. Threaded generation (v0.2) will
# replace `_sketch_rng` with per-block or counter-based (Philox) streams without changing the API.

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
