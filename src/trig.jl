# Subsampled randomised trigonometric transforms (SRFT, SRHT).
#
# v0.2 plan: dev/notes/v0.2-trig-transforms.md. Step 2: the fast Walsh–Hadamard transform kernel.

"""
    _fwht!(x::AbstractVector) -> x
    _fwht!(X::AbstractMatrix) -> X

Overwrite `x` with `H * x`, where `H` is the unnormalised `m̃ × m̃` Walsh–Hadamard matrix in
natural (Sylvester) order, `H₁ = [1]`, `H₂ₙ = [Hₙ Hₙ; Hₙ -Hₙ]`, with entries ±1 and
`H' * H = m̃ * I`. For a matrix, transform each column. The length `m̃` must be a power of 2.

Cost: `m̃ log₂ m̃` additions and subtractions per column, no multiplications, so any
`T <: Number` works. In floating point, `‖fl(Hx) − Hx‖ ≤ log₂(m̃) · u · ‖Hx‖` to first order
(`u` the unit roundoff): each of the `log₂ m̃` butterfly stages rounds each entry once, and the
later stages scale every error by the same factor as the data.

This is the naive version: one pass over `x` per stage. The cache-blocked kernel (plan step 6)
must agree with it.
"""
function _fwht!(x::AbstractVector)
    Base.require_one_based_indexing(x)
    n = length(x)
    _check_pow2(n)
    h = 1
    @inbounds while h < n
        for i in 1:(2h):n, j in i:(i + h - 1)
            a = x[j]
            b = x[j + h]
            x[j] = a + b
            x[j + h] = a - b
        end
        h *= 2
    end
    return x
end

function _fwht!(X::AbstractMatrix)
    Base.require_one_based_indexing(X)
    _check_pow2(size(X, 1))
    for c in axes(X, 2)
        _fwht!(view(X, :, c))
    end
    return X
end

function _check_pow2(n::Integer)
    (n >= 1 && ispow2(n)) ||
        throw(ArgumentError("transform length must be a power of 2; got $n"))
    return nothing
end
