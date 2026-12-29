# Goldman (2009), Memory without Feedback in a Neural Network, Neuron 61:621-634,
# doi:10.1016/j.neuron.2008.12.012. Single source of the reconstructed examples'
# literals, the unit lower shift, closed-form dynamics and recovery metrics.
# The source cases, page references and exact/reconstructed status of each item are
# in examples/README.md; this file does not restate them.
# Conventions: W has target rows and source columns; the generator is
# G = (W - I)/tau; lower Schur factor T = Q' * W * Q; dimensionless time s = t/tau.
module Goldman2009

using LinearAlgebra: I, diagm

export FIGURE4, U2, R0, Q3, W3, unit_shift, rotated_chain, generator,
    chain_modes, equal_readout, energy_fractions, sign_alignment

# Unnormalized source patterns [1,-1] and [1,1] as columns. Q2 = U2/sqrt(2) is the
# common orthonormal, determinant-one Schur basis, so T = U2' * W * U2 / 2. Paper-scaled
# mode coefficients are c = U2 \ r, while unit-column coordinates Q2' * r = sqrt(2) * c.
const U2 = [1 1; -1 1]
# Post-pulse state of every Figure 4 response.
const R0 = [2, 0]

# Figure 4 (p.626) printed weights, exact; T is the lower factor in the basis Q2.
# `response(s)` is r(s) from R0 and `coefficients(s)` is c(s) = U2 \ r(s).
const FIGURE4 = (
    A = (W = [1//2 1//2; 1//2 1//2], T = [0//1 0; 0 1],
        response = s -> [1 + exp(-s), 1 - exp(-s)],
        coefficients = s -> [exp(-s), one(exp(-s))]),
    B = (W = [1//2 -1//2; 1//2 -1//2], T = [0//1 0; 1 0],
        response = s -> exp(-s) .* [2 + s, s],
        coefficients = s -> exp(-s) .* [1, 1 + s]),
    C = (W = [1//2 -3//10; 1//2 -3//10], T = [0//1 0; 4//5 1//5],
        response = s -> [5exp(-4s / 5) - 3exp(-s), 5exp(-4s / 5) - 5exp(-s)],
        coefficients = s -> [exp(-s), 5exp(-4s / 5) - 4exp(-s)]),
)

"""
    unit_shift(n, T = Float64)

The unit lower shift `J` with `J[i + 1, i] = 1` and zeros elsewhere: the single
Jordan chain of the source's reverse-Schur construction (p.633). Its support is the
planted mode-factor support `supp(J)`.
"""
unit_shift(n::Integer, ::Type{T} = Float64) where {T} = diagm(-1 => ones(T, n - 1))

"""
    rotated_chain(Q0)

`W = Q0 * J * Q0'` for an orthogonal `Q0`, with `J = unit_shift(size(Q0, 1))` in the
element type of `Q0`.
"""
rotated_chain(Q0) = Q0 * unit_shift(size(Q0, 1), eltype(Q0)) * Q0'

# Figure 3-style instance (not the source's unreported basis): the Householder
# reflection of v = (1, 2, 2), I - 2vv'/9, with columns 1 and 2 swapped; an exact
# rational, nonsymmetric, determinant-one basis.
const Q3 = [-4 7 -4; 1 -4 -8; -8 -4 1] .// 9
const W3 = rotated_chain(Q3)

generator(W, tau) = (W - I) / tau

"""
    chain_modes(s, n)

Planted-mode response `z_k(s) = exp(-s) * s^(k-1) / (k-1)!`, `k = 1, ..., n`, of the
rotated unit chain from `r0 = Q0 * e1`; `r(s) = Q0 * z(s)`. The largest mode is
evaluated in `BigFloat` and the others by the recurrence `z_(k+1) = z_k * s / k` in both
directions from it, so an underflowing `exp(-s)` does not affect the later modes. The
recurrence runs in at least `Float64`; the result has the precision of `float(s)`.
"""
function chain_modes(s, n::Integer)
    t, _ = promote(float(s), 1.0)
    z = fill(exp(-t), n)
    if n > 0
        # z[m + 1] is the largest mode for s >= 0. Compared in BigFloat, where the integer
        # bound n - 1 is exact; it may not be representable in the precision of s.
        x = big(t)
        m = x >= n - 1 ? n - 1 : x > 0 ? floor(Int, x) : 0
        z[m + 1] = exp(-x) * x^m / factorial(big(m))
        for k in (m + 1):(n - 1)
            z[k + 1] = z[k] * t / k
        end
        for k in m:-1:1
            z[k] = z[k + 1] * k / t
        end
    end
    return convert(Vector{typeof(float(s))}, z)
end

"""
    equal_readout(s, n)

Equal-weight readout `y(s) = c' * r(s)` with `c = Q0 * ones(n)`:
`exp(-s) * sum(s^k / k!, k = 0, ..., n - 1)`, the source's equation (1) reference,
not its optimized Figure 6C readout.
"""
equal_readout(s, n::Integer) = sum(chain_modes(s, n))

"""
    energy_fractions(T)

Fractions of `sum(abs2, T)` on the four disjoint lower-convention regions, which sum
to one: `diagonal_energy_fraction`, `planted_support_score` (first subdiagonal, the
planted mode-factor support `supp(J)`), `upper_energy_fraction` (strict upper
triangle, the Schur-term entries) and `off_chain_energy_fraction` (below the first
subdiagonal, the chain motif-mask entries). Also `candidate_chain_score`, the
standard chain support (diagonal plus first subdiagonal); it overlaps the diagonal
and planted fractions and is not a fifth region. Neither support score is a score
on the dense observed W's support. Throws for a zero matrix, where no fraction is
defined.
"""
function energy_fractions(T::AbstractMatrix)
    size(T, 1) == size(T, 2) || throw(ArgumentError("T must be square, got $(size(T))"))
    total = sum(abs2, T)
    iszero(total) && throw(ArgumentError("energy fractions are undefined for a zero matrix"))
    diagonal = planted = upper = off_chain = zero(total)
    for j in axes(T, 2), i in axes(T, 1)
        e = abs2(T[i, j])
        if i == j
            diagonal += e
        elseif i == j + 1
            planted += e
        elseif i < j
            upper += e
        else
            off_chain += e
        end
    end
    return (diagonal_energy_fraction = diagonal / total, planted_support_score = planted / total,
        upper_energy_fraction = upper / total, off_chain_energy_fraction = off_chain / total,
        candidate_chain_score = (diagonal + planted) / total)
end

"""
    sign_alignment(Q, Q0)

Column signs `d` and `sign_aligned_basis_error = norm(Q * Diagonal(d) - Q0)` (Frobenius),
with `d[k] = +1` when `dot(Q[:, k], Q0[:, k]) >= 0` (a zero product, a tie, takes +1)
and `-1` otherwise; this `d` minimizes the error over sign diagonals. No permutation:
use only for the nilpotent-chain cases, whose exact lower Schur bases are unique up
to column signs.
"""
function sign_alignment(Q::AbstractMatrix, Q0::AbstractMatrix)
    size(Q) == size(Q0) || throw(ArgumentError("bases differ in size: $(size(Q)) and $(size(Q0))"))
    signs = [sum(Q[:, k] .* Q0[:, k]) >= 0 ? 1 : -1 for k in axes(Q, 2)]
    return (signs = signs, sign_aligned_basis_error = sqrt(sum(abs2, Q .* signs' .- Q0)))
end

end
