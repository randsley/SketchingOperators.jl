# Threading: split a range of independent work items into contiguous chunks, one task per chunk.
#
# Every output entry is computed by exactly one task, with the same operations in the same order
# whatever the number of tasks, so results are bitwise identical for any thread count. The task
# count only decides who computes what.
#
# Plan: dev/notes/v0.2-threading.md.

# Below this much work (in elementary operations, as each caller counts them) a product or a
# generation runs on the calling task: spawning costs microseconds. Measured on an Apple M1,
# 1 task against 4: SRHT left product at 2¹⁵ operations 7.2 against 8.6 µs, at 2¹⁷ 28 against
# 22.5 µs, at 2¹⁹·⁶ 116 against 32 µs; SASO right product at 2¹⁷ 21 against 9.5 µs.
const _THREAD_MIN_WORK = 1 << 17

"""
    _ntasks(work, cap = Threads.nthreads()) -> Int

Number of tasks for a job of `work` elementary operations: 1 with one thread or below
`_THREAD_MIN_WORK`, otherwise `min(cap, Threads.nthreads())`.
"""
function _ntasks(work::Integer, cap::Integer = Threads.nthreads())
    nt = Threads.nthreads()
    (nt == 1 || work < _THREAD_MIN_WORK) && return 1
    return max(1, min(Int(cap), nt))
end

# The t-th of nt nearly equal contiguous pieces of r (t in 1:nt).
@inline function _chunk(r::AbstractUnitRange{Int}, nt::Int, t::Int)
    n = length(r)
    lo = first(r) + div((t - 1) * n, nt)
    hi = first(r) + div(t * n, nt) - 1
    return lo:hi
end

"""
    _foreach_chunk(f, r, ntasks; align = 1)

Call `f(chunk, t)` for `t = 1, …, nt`, where the chunks are `nt` contiguous pieces of `r`, at most
`ntasks` and at most one per `align` items, and `t` numbers the task (for per-task scratch). Every
chunk but the last starts and ends on a multiple of `align` items from `first(r)`: when tasks write
neighbouring entries of one array, aligning to a cache line keeps them off each other's lines
(false sharing). With `nt ≤ 1` this is a plain call on the current task and allocates nothing;
otherwise `nt - 1` tasks are spawned, the first chunk runs on the current task, and all are waited
for (an error in any task is rethrown).
"""
function _foreach_chunk(f::F, r::AbstractUnitRange{Int}, ntasks::Int; align::Int = 1) where {F}
    n = length(r)
    units = cld(n, align)
    nt = min(ntasks, units)
    if nt <= 1
        n == 0 || f(r, 1)
        return nothing
    end
    tasks = Vector{Task}(undef, nt - 1)
    for t in 2:nt
        c = _aligned_chunk(r, units, nt, t, align)
        tasks[t - 1] = Threads.@spawn f(c, t)
    end
    f(_aligned_chunk(r, units, nt, 1, align), 1)
    foreach(wait, tasks)
    return nothing
end

# Chunk t of nt when r is cut into `units` groups of `align` items (the last group may be short).
@inline function _aligned_chunk(r::AbstractUnitRange{Int}, units::Int, nt::Int, t::Int, align::Int)
    u = _chunk(1:units, nt, t)
    lo = first(r) + (first(u) - 1) * align
    hi = min(first(r) + last(u) * align - 1, last(r))
    return lo:hi
end

# Items of type T per cache line, for `align`. 128 bytes covers the 64-byte lines of x86 and the
# 128-byte lines of Apple silicon.
_line_items(::Type{T}) where {T} = max(1, 128 ÷ max(1, sizeof(T)))
