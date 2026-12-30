# Permutation rounding (Appendix F of arXiv:2612.02840v1, "Permutation
# reconstruction") and a ring-order recovery error for the EPG experiment (the
# error is an evaluation added by this replication, not from the paper).

# Exact magnitude: abs of a signed integer (or a rational with signed parts)
# overflows at typemin, so widen first. Floats are ordinary abs.
magnitude(x::Union{Signed, Rational{<:Signed}}) = abs(widen(x))
magnitude(x::Real) = abs(x)

"""
    greedy_permutation(Q) -> p

Round a square real matrix to a permutation greedily, as in the paper's Appendix F:
repeatedly take the largest remaining `|Q[i, j]|` over unused rows `i` and
unused columns `j`, set `P[i, j] = 1`, and retire row `i` and column `j`.

Returns `p` with `P[p[j], j] = 1`, so the recovered matrix `P' * A * P` equals
`A[p, p]`. Only magnitudes matter: no sign canonicalization is applied, so `Q`
and `Q * D` give the same `p` for any diagonal sign matrix `D`. Integer
magnitudes are compared exactly, including `typemin`. Exact ties in
`|Q[i, j]|` go to the smallest row index, then the smallest column index (an
implementation convention; the paper does not specify ties). A 0x0 input
returns an empty permutation. Non-square or non-finite input throws an
`ArgumentError`. Cost is O(n^3), which is ample for the n = 46 EPG matrix.
"""
function greedy_permutation(Q::AbstractMatrix{<:Real})
    Base.require_one_based_indexing(Q)
    n = size(Q, 1)
    size(Q, 2) == n || throw(ArgumentError("Q must be square, got size $(size(Q))"))
    all(isfinite, Q) || throw(ArgumentError("Q must be finite"))
    p = zeros(Int, n)
    rowfree, colfree = trues(n), trues(n)
    for _ in 1:n
        # Row-major scan with a strict comparison keeps the first maximum,
        # which is the smallest row and then the smallest column among ties.
        bi = bj = 0
        for i in 1:n, j in 1:n
            rowfree[i] && colfree[j] || continue
            if bi == 0 || magnitude(Q[i, j]) > magnitude(Q[bi, bj])
                bi, bj = i, j
            end
        end
        p[bj] = bi
        rowfree[bi] = colfree[bj] = false
    end
    return p
end

"""
    cyclic_kendall_error(groups, recovered) -> (; error, discordant, comparable, alignment)

Normalized Kendall discordance between a recovered ring order and a reference
cyclic weak order (this replication's EPG recovery metric, not from the paper).

`groups` lists the reference tie groups (glomeruli) in their cyclic order;
together they must partition `1:n`, and each must be nonempty. `recovered` is
a permutation of `1:n` listing the recovered ring, `recovered[k]` being the
neuron at position `k`.

An alignment cuts both rings into linear orders. The reference is cut only at
a group boundary: group `reference_cut` comes first, then the following groups
cyclically, with each group's members tied. The recovered ring may be cut
anywhere: `recovered[recovered_cut]` comes first, then the following positions
cyclically, or the preceding positions when `reflected` is true. A comparable
pair is two neurons in different reference groups; it is discordant when the
two linear orders rank it oppositely. Pairs inside one group are tied in the
reference and excluded, so `comparable` is the same for every alignment.

`error` is the minimum over all alignments of `discordant / comparable`, and
`alignment` is the minimizing `(; reference_cut, recovered_cut, reflected)`.
Ties between alignments go to the first in the order: `reflected = false`
before `true`, then increasing `reference_cut`, then increasing
`recovered_cut`. With no comparable pair (fewer than two groups), `error` is
`missing`, both counts are 0 and `alignment` is `nothing`.
"""
function cyclic_kendall_error(groups::AbstractVector{<:AbstractVector{<:Integer}},
        recovered::AbstractVector{<:Integer})
    n = length(recovered)
    all(!isempty, groups) || throw(ArgumentError("reference groups must be nonempty"))
    sort!(reduce(vcat, groups; init = Int[])) == 1:n ||
        throw(ArgumentError("reference groups must partition 1:$n"))
    isperm(recovered) || throw(ArgumentError("recovered order must be a permutation of 1:$n"))
    K = length(groups)
    group = zeros(Int, n)
    for (g, members) in enumerate(groups), x in members
        group[x] = g
    end
    position = invperm(Int.(recovered))   # signed: the ranks below subtract before mod
    comparable = count(group[x] != group[y] for x in 1:n for y in (x + 1):n)
    comparable == 0 && return (; error = missing, discordant = 0, comparable = 0, alignment = nothing)

    best_discordant, best_alignment = typemax(Int), nothing
    refrank = zeros(Int, n)
    recrank = zeros(Int, n)
    for reflected in (false, true), c in 1:K, s in 1:n
        for x in 1:n
            refrank[x] = mod(group[x] - c, K)
            recrank[x] = reflected ? mod(s - position[x], n) : mod(position[x] - s, n)
        end
        discordant = 0
        for x in 1:n, y in (x + 1):n
            group[x] == group[y] && continue
            discordant += (refrank[x] < refrank[y]) != (recrank[x] < recrank[y])
        end
        if discordant < best_discordant
            best_discordant = discordant
            best_alignment = (; reference_cut = c, recovered_cut = s, reflected)
        end
    end
    return (; error = best_discordant / comparable, discordant = best_discordant, comparable,
        alignment = best_alignment)
end
