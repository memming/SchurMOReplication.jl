# Exact two-complex-pair 5x5 oracle: the single source of these literals for code.
# Lower quasi-Schur T has diagonal blocks I+2J, -I+3J and 4 (J = [0 -1; 1 0]); its
# eigenvalues 1 +- 2i, -1 +- 3i and 4 are distinct. A = Q5 * T * Q5' exactly, with Q5
# from five_by_five_fixtures.jl (not included here, so both files can be loaded
# together). Under the chain mask the unweighted motif cost is 9 at Q5 (only
# T[3, 1] = 3 is penalized) and 0 at Q5 * R, where R's first block is the Givens
# [c s; -s c] with c = 4/5, s = 3/5 (angle atan(3, 4)). sum(A .^ 2) = 120.
const TWO_PAIR_5 = (
    T = Rational{Int}[1 -2 0 0 0; 2 1 0 0 0; 3 4 -1 -3 0; 0 0 3 -1 0; 0 0 0 7 4],
    A = (1 // 25) * Rational{Int}[22 -98 -68 -58 107; 42 47 2 62 52; 2 32 37 22 12;
        2 57 112 -3 -63; 12 -8 22 107 -3],
    block_sizes = (2, 2, 1),
    witness_angle = atan(3, 4),
    motif_at_Q5 = 9 // 1,
    motif_at_witness = 0 // 1,
)
