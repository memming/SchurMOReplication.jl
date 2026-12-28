# Canonical 5x5 fixtures with exactly known solutions (lower Schur convention,
# T = Q' * A * Q). This file is the single source of the literals. All entries are
# exact rationals: no random numbers or seeds.

using LinearAlgebra: I

# Known basis Q5 = H * P with H = (2/5) * ones(5, 5) - I (symmetric involution) and
# P = I[:, [2, 3, 4, 5, 1]] (an even 5-cycle). Q5 is rational, orthogonal, has
# determinant +1, and is nonsymmetric, so transpose mistakes cannot hide.
const Q5 = (1 // 5) * [2 2 2 2 -3; -3 2 2 2 2; 2 -3 2 2 2; 2 2 -3 2 2; 2 2 2 -3 2]

# Predeclared non-solution starts for solver recovery, fixed before any run:
# Q5 * G(1, 5) and Q5 * G(2, 4), with the exact Pythagorean rotation
# c = 399/401, s = 40/401 (399^2 + 40^2 = 401^2). The known solution Q5 is not a
# recovery start.
const GIVENS_C = 399 // 401
const GIVENS_S = 40 // 401

function givens5(i, j)
    G = Matrix{Rational{Int}}(I, 5, 5)
    G[i, i] = GIVENS_C
    G[j, j] = GIVENS_C
    G[i, j] = -GIVENS_S
    G[j, i] = GIVENS_S
    return G
end

const RECOVERY_STARTS = [Q5 * givens5(1, 5), Q5 * givens5(2, 4)]

# Predeclared recovery acceptance (2026-11-06, before any run): every recovery
# restart is valid and reaches an absolute objective gap of at most 1e-10.
const RECOVERY_OBJECTIVE_GAP = 1e-10

# (1) Dense hidden chain: distinct real spectrum, chain motif.
const CHAIN_5 = (
    T = Rational{Int}[-2 0 0 0 0; 1 -1 0 0 0; 0 2 0 0 0; 0 0 3 1 0; 0 0 0 4 2],
    A = (1 // 5) * [2 -2 -6 -10 6; 8 4 10 6 2; 4 15 1 2 -2; 0 6 12 -2 -6; -4 2 -2 9 -5],
    beta = 1, lambda = 1 // 2, optimum = 0 // 1, frobenius_squared = 40 // 1,
)

# (2) Banded: CHAIN_5's T plus a second subdiagonal (1, -1, 2).
const BAND_5 = (
    T = Rational{Int}[-2 0 0 0 0; 1 -1 0 0 0; 1 2 0 0 0; 0 -1 3 1 0; 0 0 2 4 2],
    A = (1 // 25) * [-2 -32 -32 -32 18; 48 18 68 18 18; 28 73 23 -2 -2;
        -2 43 68 -32 -32; -2 18 -7 43 -7],
    beta = 2, lambda = 1 // 2, optimum = 0 // 1, frobenius_squared = 46 // 1,
    # Value at the same witness under the chain mask (beta = 1): (1 + 1 + 4) / 2.
    # Not claimed to be the chain global optimum.
    chain_value_at_witness = 3 // 1,
)

# (3) Weighted eigenbasis: symmetric A with spectrum -2..2 and mask fill(2). On
# O(5) the motif term is the constant 4 * norm(A)^2 = 40 and the Schur term is
# nonnegative, so the global minimum is 40 / 2 = 20, attained at eigenbases.
const WEIGHTED_5 = (
    T = Rational{Int}[-2 0 0 0 0; 0 -1 0 0 0; 0 0 0 0 0; 0 0 0 1 0; 0 0 0 0 2],
    A = (1 // 5) * [2 0 -2 -4 -6; 0 -2 6 4 2; -2 6 -1 2 0; -4 4 2 0 -2; -6 2 0 -2 1],
    mask = fill(2 // 1, 5, 5), lambda = 1 // 2, optimum = 20 // 1,
    frobenius_squared = 10 // 1, motif_constant = 40 // 1,
)

# (4) Nilpotent lower Jordan chain J5 (defective: one eigenvalue 0 of multiplicity
# 5). Known zero-loss witness I for A = J5; a hidden variant uses witness Q5. Only
# known-solution, nilpotency, and reconstruction checks are claimed.
const NILPOTENT_5 = (
    T = Rational{Int}[0 0 0 0 0; 1 0 0 0 0; 0 1 0 0 0; 0 0 1 0 0; 0 0 0 1 0],
    A = Rational{Int}[0 0 0 0 0; 1 0 0 0 0; 0 1 0 0 0; 0 0 1 0 0; 0 0 0 1 0],
    A_hidden = (1 // 25) * [6 -4 -4 -4 21; 16 6 6 6 6; 6 21 -4 -4 -4;
        6 -4 21 -4 -4; 6 -4 -4 21 -4],
    beta = 1, lambda = 1 // 2, optimum = 0 // 1, frobenius_squared = 4 // 1,
)

# (5) Lower real Schur target with spectrum 1 +- 2i, -1, 2, 3 (the 2x2 block has
# trace 2 and determinant 5). Baseline reconstruction only; T[3, 1] is a skip
# coupling, so this is not a chain motif, and no penalty claim is made.
const COMPLEX_BASELINE_5 = (
    T = Rational{Int}[1 -2 0 0 0; 2 1 0 0 0; 3 4 -1 0 0; 0 0 5 2 0; 0 0 0 6 3],
    A = (1 // 25) * [51 -54 -24 -34 76; 76 71 26 66 26; 36 56 61 26 -14;
        6 51 106 -29 -44; -4 -34 -4 111 -4],
    block_trace = 2 // 1, block_determinant = 5 // 1, real_eigenvalues = [-1, 2, 3],
    frobenius_squared = 110 // 1,
)
