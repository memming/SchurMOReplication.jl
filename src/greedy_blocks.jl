# Mixed-block greedy baseline after Appendix C, Algorithm 5 of arXiv:2612.02840v1, for
# distinct returned spectra with 1x1 and 2x2 real Schur blocks. As in greedy_schur,
# the neighborhood is the adjacent block transpositions or, as in the paper, every
# block transposition. Labelled interpretations:
#   - Canonical upper LAPACK factors (U, Z) are reordered with trexc, and the 2x2
#     blocks' plane rotations are kept separately in lower coordinates, applied only
#     for scoring and for the returned basis Q = Z F R. trexc requires Schur canonical
#     form (equal-diagonal 2x2 blocks), which a rotated nonnormal block can lose, so
#     the literal "OrdSchur on the theta-optimized T" is not applied.
#   - OptimizeTheta is underdefined. Every canonical ordering or candidate starts at
#     zero angles; cyclic coordinate passes visit the complex blocks in lower order,
#     score the caller's ordered grid plus the current angle, and accept strict
#     improvements, until an unchanged pass or the pass cap. No global angular
#     optimum is claimed.
#   - Reflections need no search: a reflection is a rotation times a coordinate sign
#     flip, which preserves every squared motif entry.

"""
    greedy_schur_blocks(A, M; block_orders, angle_grid, max_sweeps, max_angle_sweeps, neighborhood)

Greedy Schur reordering over 1x1 and 2x2 real Schur blocks, with the plane angle of
each 2x2 block chosen from `angle_grid` (distinct finite angles in `[0, pi)`,
including 0). `block_orders` are permutations of the block IDs `1:m`, numbered in
the lower-convention default LAPACK order. All orders, the grid and the finite caps
`max_sweeps` and `max_angle_sweeps` are caller supplied; of these the paper reports
only the number of restarts (Table D1: the same as SchurMO).

`neighborhood` is required, as in `greedy_schur`, over the m blocks: `:adjacent_swaps`
reorders the current canonical factor once per adjacent block pair (LAPACK `trexc!`);
`:all_swaps` exchanges every pair of lower block positions p < q by two `trexc!` moves
(one when q = p + 1, bitwise the adjacent candidate), the other blocks staying in place.
Each candidate re-reads the block sizes after every move, re-optimizes the angles from
zero, and each sweep accepts the first lowest strict decrease of the unweighted motif
cost of `R' (F U F) R`. A failed reorder, an unexpected block split or a nonfinite cost ends
the restart as an incomplete neighborhood, keeping the last valid paired state. A
nonfinite cost met during an angular search makes that search incomplete
(`angle_stop = :nonfinite_angle_cost`) and keeps its last finite angles; at the
initial ordering this ends the restart with stop `:incomplete_angular_search`.
Inputs with only 1x1 blocks use `greedy_schur`'s restart unchanged.

Returns `(status, selected, restarts, profile)`. Each record has `greedy_schur`'s
fields (including `neighborhood` and `accepted_swaps` or `accepted_pairs`), with `order`
the block order, plus owned copies of the canonical upper factor
and basis (`canonical_T`, `canonical_Q`) and the Givens `rotations` applied in lower
coordinates (working precision), so that `Q = canonical_Q[:, n:-1:1] * R`; and
`block_sizes` (lower order), `angles` and `rotation_rows` of the complex blocks,
`angle_passes`, `angle_stop`, `angle_evaluations`, `angle_pass_cap_stops` (angular searches,
initial and candidates, that ended at the pass cap), `initial_zero_angle_motif_loss` and
`determinant`. Failure records keep the same fields. Selection uses the factor motif
cost; ties go to the lower index. Repeated returned eigenvalues are rejected.
"""
function greedy_schur_blocks(A::AbstractMatrix, M::AbstractMatrix; block_orders, angle_grid,
        max_sweeps, max_angle_sweeps, neighborhood)
    return __greedy_schur_blocks(A, M, LinearAlgebra.schur; block_orders, angle_grid, max_sweeps,
        max_angle_sweeps, neighborhood)
end

# The public entry with the Schur factorization injectable (tests of its failure).
function __greedy_schur_blocks(A, M, factorize; block_orders, angle_grid, max_sweeps, max_angle_sweeps,
        neighborhood)
    __greedy_check_inputs(A, M, max_sweeps, neighborhood)
    grid = __greedy_angle_grid(angle_grid, max_angle_sweeps)
    orders = [collect(order) for order in block_orders]
    isempty(orders) && throw(ArgumentError("block_orders must contain at least one permutation"))
    matrix, mask = __greedy_lapack_inputs(A, M)
    factor, failed = __greedy_factor(matrix, mask, orders; neighborhood, factorize, audit = true)
    if failed !== nothing
        records = [merge(r, __greedy_plain_fields(r, Int[], :not_run)) for r in failed.restarts]
        return (status = failed.status, selected = failed.selected, restarts = records,
            profile = __greedy_profile(grid, max_sweeps, max_angle_sweeps))
    end
    return __greedy_blocks(matrix, mask, factor.T, factor.Z, orders, grid, max_sweeps, max_angle_sweeps;
        neighborhood)
end

# Block fields of a record with no angular work (all-1x1 or failure records).
__greedy_plain_fields(record, sizes, angle_stop) = (; block_sizes = sizes, angles = Float64[],
    rotation_rows = Int[], angle_passes = 0, angle_stop, angle_evaluations = 0, angle_pass_cap_stops = 0,
    initial_zero_angle_motif_loss = record.initial_factor_motif_loss,
    determinant = record.Q === nothing ? nothing : det(record.Q))

function __greedy_angle_grid(angle_grid, max_angle_sweeps)
    max_angle_sweeps isa Integer && max_angle_sweeps >= 0 || throw(ArgumentError(
        "max_angle_sweeps must be a nonnegative integer"))
    angles = vec(collect(angle_grid))                              # one traversal, column-major for a matrix grid
    all(theta -> theta isa Real, angles) || throw(ArgumentError("angle_grid must hold real angles"))
    grid = [Float64(theta) + 0.0 for theta in angles]              # + 0.0 maps -0.0 to 0.0
    # Float64(pi) rounds below the irrational pi; it represents pi, a period away from 0.
    !isempty(grid) && all(theta -> isfinite(theta) && 0 <= theta < Float64(pi), grid) && allunique(grid) &&
        0.0 in grid || throw(ArgumentError(
        "angle_grid must hold distinct finite angles in [0, pi), including 0"))
    return grid
end

# Block sizes of an upper quasi-triangular factor, read from its subdiagonal.
function __greedy_block_sizes(U)
    sizes, i, n = Int[], 1, size(U, 1)
    while i <= n
        push!(sizes, i < n && U[i + 1, i] != 0 ? 2 : 1)
        i += last(sizes)
    end
    return sizes
end

# Supplied canonical pair of A: Schur canonical form (zero below the first
# subdiagonal; disjoint 2x2 blocks with equal diagonals and off-diagonals of opposite
# sign, compared by sign rather than by product) and paired geometry within the record
# tolerance. Returns the block sizes in upper order.
function __greedy_canonical(A, U, Z)
    n = size(A, 1)
    size(U) == size(Z) == (n, n) && eltype(U) == eltype(Z) == eltype(A) || throw(ArgumentError(
        "U and Z must be $n x $n with the element type of A"))
    all(isfinite, U) && all(isfinite, Z) || throw(ArgumentError("U and Z must be finite"))
    all(U[i, j] == 0 for j in 1:n for i in (j + 2):n) || throw(ArgumentError(
        "U must be zero below its first subdiagonal"))
    all(i -> U[i + 1, i] == 0 || U[i + 2, i + 1] == 0, 1:(n - 2)) || throw(ArgumentError(
        "2x2 blocks of U must be disjoint"))
    sizes = __greedy_block_sizes(U)
    for (row, s) in zip(cumsum([1; sizes[1:(end - 1)]]), sizes)
        s == 2 || continue
        U[row, row] == U[row + 1, row + 1] && U[row, row + 1] != 0 &&
            signbit(U[row, row + 1]) != signbit(U[row + 1, row]) || throw(ArgumentError(
            "the 2x2 block at rows $row:$(row + 1) is not standardized (equal diagonal, opposite off-diagonal signs)"))
    end
    tolerance = 200 * n * eps(eltype(A))
    norm(Z' * Z - I) <= tolerance && norm(Z * U * Z' - A) / max(1, norm(A)) <= tolerance ||
        throw(ArgumentError("Z is not orthogonal, or Z * U * Z' does not reconstruct A"))
    return sizes
end

# Disjoint lower-coordinate Givens rotations [c s; -s c] of the complex blocks
# starting at `rows`, in the working precision F.
__greedy_rotations(rows, angles, ::Type{F}) where {F} =
    [LinearAlgebra.Givens(r, r + 1, F(cos(theta)), F(sin(theta))) for (r, theta) in zip(rows, angles)]

# R' * L * R for the product R of disjoint rotations.
__greedy_rotated(L, rotations) = __greedy_rotated!(similar(L), L, rotations)

# The same into the caller's workspace C (same size and type as L): C is overwritten by
# L, then rotated in place with the same operations in the same order.
function __greedy_rotated!(C, L, rotations)
    copyto!(C, L)
    for G in rotations
        LinearAlgebra.lmul!(G', C)
        LinearAlgebra.rmul!(C, G)
    end
    return C
end

# OptimizeTheta (labelled interpretation; see the header) on the lower factor L.
# A nonfinite cost (at the zero-angle start or any trial) ends the search as
# incomplete, stop :nonfinite_angle_cost, keeping the last committed finite angles and
# cost; `failure` names the block (0 for the start) and angle. It is never read as an
# unchanged pass.
#
# `incremental` (default) makes exactly the decisions of the full-cost path
# (`incremental = false`, the reference), with fewer full evaluations. A trial angle of
# block b changes only rows and columns r, r + 1 of the rotated factor; the motif cost p
# of those rows and columns (O(n); its terms are bitwise terms of the full sum, see
# __greedy_strips!) pre-screens the trials. Justification: let
# u = eps / 2, a = (N - 1) u and b = (K - 1) u for the N = n^2 terms of the full sum and
# the K <= 4n terms of p. With nonnegative summands every intermediate sum is bounded
# by its final sum, so a trial with partial p and computed full cost F, against the
# trial with the lowest partial q and computed full cost G, satisfies
#     p - q <= (1 + a) F - (1 - a) G + b (p + q).
# A trial that could be chosen has F <= G and F <= C, C >= the committed full cost, so
# p - q <= 2 a C + b (p + q) for a <= 1; the implemented threshold
# 2 eps (N C + K (p + q)) exceeds this, so a trial beyond it is never chosen. Every
# other trial, and any trial whose p is nonfinite or whose full cost could overflow
# (C + p >= floatmax / 4), is evaluated in full and compared in grid order with the
# original strict rule; a skipped trial has a finite full cost. A screened-out current
# angle cannot be chosen, so the lowest-p trial strictly improves on it; when that
# trial is the only one left, finite and safe from overflow, it is committed without its
# full cost, which is evaluated when next needed (`stale`), and C stays an upper bound.
# The returned cost is the full cost of the final angles, bitwise the reference's, and
# `evaluations` counts scored angle states (the start and every trial) as the reference
# does. The grid is read in Float64, as the reference's angle vector holds it. A mask
# with an abstract element type (entries of mixed precision) mixes term and sum
# precisions, which the threshold does not cover, and a nonfinite factor makes zero-weight
# terms matter (0 * Inf); both take the full-cost path.
# Full costs that the screen keeps are computed together (__greedy_batch_costs!) from the
# maintained committed factor W and the trials' changed entries, bitwise as the
# reference computes each. They dominate when the cost cannot depend on b's angle: when
# rows r and r + 1, columns r and r + 1 and the 2x2 core carry equal weights (`tied`),
# as inside a diagonal block of a modular mask, a rotation leaves every weighted row
# pair, column pair and the core's weighted norm unchanged, so all trials tie up to
# roundoff and the reference's choice among them is decided by roundoff. Such a block
# skips the screen and costs every trial in full.
# `trace`, when a vector, receives (block, chosen angle) for every completed visit.
function __greedy_angles(L, M, rows, grid, max_passes; incremental = true, trace = nothing)
    grid = Float64.(vec(grid))
    # One rotated-factor workspace per search, overwritten by every cost evaluation (only
    # the scalar motif cost is kept), instead of a fresh n x n copy per evaluation.
    work = similar(L)
    F = eltype(L)
    cost(angles) = __motif_losses(__greedy_rotated!(work, L, __greedy_rotations(rows, angles, F)), M, 0).motif
    angles = zeros(length(rows))
    zero_cost = current = cost(angles)
    evaluations, passes, failure = 1, 0, nothing
    stop = isempty(rows) ? :no_complex_blocks : :angle_pass_cap
    # Incremental state: rows r, r + 1 (hr) and columns r, r + 1 (hc) of L after the
    # rotations of blocks k < b; `later` marks the indices of blocks k > b; the committed
    # rotations (cs, sn), in precision F as in __greedy_rotations; the partial costs, the
    # trials needing a full cost and their full costs.
    n, S, ng = size(L, 1), promote_type(F, eltype(M)), length(grid)
    incremental &= isconcretetype(S) && all(isfinite, L)
    hr, hc, later = similar(L, 2, n), similar(L, n, 2), falses(n)
    cs, sn = ones(F, length(rows)), zeros(F, length(rows))
    # Trial rotations: the grid's and, last, the current angle's (set at each visit).
    cg, sg = [[F(cos(theta)) for theta in grid]; one(F)], [[F(sin(theta)) for theta in grid]; zero(F)]
    lane_partials, need, fulls = zeros(S, ng + 1), falses(ng), zeros(S, ng)
    partials = view(lane_partials, 1:ng)
    # W: the factor rotated by the committed angles, bitwise __greedy_rotated!'s (each
    # commit rewrites rows and columns r, r + 1 with the committed trial's entries);
    # `active`: the nonzero mask positions in column-major order; R3 and C3: rows and
    # columns r, r + 1 of every trial, trial index first.
    W, active = copy(work), findall(!iszero, M)          # work: the zero-angle factor
    R3, C3 = similar(L, ng + 1, 2, n), similar(L, ng + 1, n, 2)
    wcost() = (s = zero(S); for p in active; s += (M[p] * W[p])^2; end; s)   # bitwise cost(angles)
    # Blocks whose rows, columns and 2x2 core carry equal weights: every trial is costed
    # in full (the reference's choice among them is decided by roundoff), with no screen.
    tied = [M[r, :] == M[r + 1, :] && M[:, r] == M[:, r + 1] && M[r, r] == M[r, r + 1] == M[r + 1, r] ==
        M[r + 1, r + 1] for r in rows]
    stale = false                      # current is then an upper bound of the committed cost
    if !isfinite(zero_cost)
        stop, failure = :nonfinite_angle_cost, (block = 0, angle = 0.0)
    elseif !isempty(rows)
        for pass in 1:max_passes
            passes, changed = pass, false
            for b in eachindex(rows)
                best, best_cost, best_t = angles[b], current, 0
                if incremental
                    copyto!(hr, view(L, rows[b]:(rows[b] + 1), :))
                    copyto!(hc, view(L, :, rows[b]:(rows[b] + 1)))
                    fill!(later, false)
                    for k in eachindex(rows)
                        if k < b
                            G = LinearAlgebra.Givens(rows[k], rows[k] + 1, cs[k], sn[k])
                            LinearAlgebra.rmul!(hr, G)
                            LinearAlgebra.lmul!(G', hc)
                        elseif k > b
                            later[rows[k]] = later[rows[k] + 1] = true
                        end
                    end
                    cg[end], sg[end] = cs[b], sn[b]
                    __greedy_strips!(R3, C3, lane_partials, L, M, hr, hc, later, rows, cs, sn, b, cg, sg)
                    p_current = lane_partials[end]
                    p_min = min(p_current, minimum(p for p in partials if isfinite(p); init = S(Inf)))
                    C = current                                    # the committed cost or a bound above it
                    safe(p) = isfinite(p) && C + p < floatmax(S) / 4
                    full(p) = !safe(p) || p - p_min <= 2 * eps(S) * (n^2 * C + 4n * (p + p_min))
                    for t in eachindex(grid)
                        need[t] = grid[t] != angles[b] && (tied[b] || full(partials[t]))
                    end
                    if !tied[b] && !full(p_current) && count(need) == 1 && safe(partials[findfirst(need)])
                        best_t = findfirst(need)
                        best, best_cost = grid[best_t], nothing                  # committed, cost stale
                    elseif tied[b] || full(p_current)         # the exact committed cost is read only if compared
                        any(need) && stale && ((current, stale) = (wcost(), false))
                        best_cost = current
                    else
                        best_cost = S(Inf)        # the current angle is above every screened trial
                    end
                    # A finite partial means finite entries: those trials share one batch.
                    best_cost === nothing || __greedy_batch_costs!(fulls,
                        [t for t in eachindex(grid) if need[t] && isfinite(partials[t])], W, M, R3, C3, active, rows[b])
                end
                for (t, theta) in enumerate(grid)
                    theta == angles[b] && continue             # the current angle is already scored
                    evaluations += 1
                    (incremental && (best_cost === nothing || !need[t])) && continue
                    if incremental && isfinite(partials[t])
                        c = fulls[t]
                    else
                        trial = copy(angles)
                        trial[b] = theta
                        c = cost(trial)
                    end
                    if !isfinite(c)
                        failure = (block = b, angle = theta)
                        break
                    end
                    c < best_cost && ((best, best_cost, best_t) = (theta, c, t))
                end
                failure === nothing || break
                trace === nothing || push!(trace, (b, best))
                # best leaves the current angle exactly when a trial was strictly lower.
                if best != angles[b]
                    angles[b], changed = best, true
                    best_cost === nothing ? (stale = true) : (current = best_cost)
                    if incremental
                        cs[b], sn[b] = F(cos(best)), F(sin(best))
                        W[rows[b]:(rows[b] + 1), :] .= view(R3, best_t, :, :)
                        W[:, rows[b]:(rows[b] + 1)] .= view(C3, best_t, :, :)
                    end
                end
            end
            failure === nothing || (stop = :nonfinite_angle_cost; break)
            changed || (stop = :angles_unchanged; break)
        end
    end
    stale && (current = wcost())
    return (; angles, rows, cost = current, zero_cost, evaluations, passes, stop, failure)
end

# Rows (R[t, :, :], 2 x n) and columns (C[t, :, :], n x 2) r = rows[b], r + 1 of the
# factor with block b at each trial rotation (cg[t], sg[t]) and every other block at
# (cs, sn), each entry formed by the same floating-point operations in the same order as
# __greedy_rotated! forms it, so each is bitwise that factor's entry; all trials in one
# pass, trial index innermost. hr and hc hold those rows and columns of L after the
# rotations of blocks k < b, which __greedy_rotated! applies before b's. b's rotation
# follows (rows as lmul!(G', .), columns as rmul!(., G)); at the indices of a block
# k > b (`later`) k's rotation comes last, so those 2x2 pieces are formed apart. The 2x2
# core sees only b's rotation, rows first. partials[t] receives the motif cost of trial
# t's entries, each position once: the partial cost of the screen (nonfinite if an entry
# is, since a zero weight times a nonfinite entry is NaN).
function __greedy_strips!(R, C, partials, L, M, hr, hc, later, rows, cs, sn, b, cg, sg)
    r, lanes = rows[b], eachindex(cg)
    fill!(partials, 0)
    @inbounds for j in axes(L, 1)
        (j == r || j == r + 1 || later[j]) && continue
        a1, a2, d1, d2 = hr[1, j], hr[2, j], hc[j, 1], hc[j, 2]
        m1, m2, m3, m4 = M[r, j], M[r + 1, j], M[j, r], M[j, r + 1]
        for t in lanes
            c, s = cg[t], sg[t]
            x1, x2 = c * a1 - s * a2, s * a1 + c * a2              # entries (r, j), (r + 1, j)
            y1, y2 = d1 * c - d2 * s, d1 * s + d2 * c              # entries (j, r), (j, r + 1)
            R[t, 1, j], R[t, 2, j], C[t, j, 1], C[t, j, 2] = x1, x2, y1, y2
            partials[t] += (m1 * x1)^2 + (m2 * x2)^2 + (m3 * y1)^2 + (m4 * y2)^2
        end
    end
    @inbounds for k in (b + 1):length(rows)
        q, ck, sk = rows[k], cs[k], sn[k]
        h11, h21, h12, h22 = hr[1, q], hr[2, q], hr[1, q + 1], hr[2, q + 1]
        v11, v12, v21, v22 = hc[q, 1], hc[q, 2], hc[q + 1, 1], hc[q + 1, 2]
        for t in lanes
            c, s = cg[t], sg[t]
            # Rows r, r + 1 at columns q, q + 1: b's row rotation, then k's column rotation.
            x1, x2 = c * h11 - s * h21, s * h11 + c * h21
            y1, y2 = c * h12 - s * h22, s * h12 + c * h22
            e11, e12, e21, e22 = x1 * ck - y1 * sk, x1 * sk + y1 * ck, x2 * ck - y2 * sk, x2 * sk + y2 * ck
            R[t, 1, q], R[t, 1, q + 1], R[t, 2, q], R[t, 2, q + 1] = e11, e12, e21, e22
            # Columns r, r + 1 at rows q, q + 1: b's column rotation, then k's row rotation.
            x1, x2 = v11 * c - v12 * s, v11 * s + v12 * c
            y1, y2 = v21 * c - v22 * s, v21 * s + v22 * c
            f11, f21, f12, f22 = ck * x1 - sk * y1, sk * x1 + ck * y1, ck * x2 - sk * y2, sk * x2 + ck * y2
            C[t, q, 1], C[t, q + 1, 1], C[t, q, 2], C[t, q + 1, 2] = f11, f21, f12, f22
            partials[t] += (M[r, q] * e11)^2 + (M[r, q + 1] * e12)^2 + (M[r + 1, q] * e21)^2 +
                (M[r + 1, q + 1] * e22)^2 + (M[q, r] * f11)^2 + (M[q + 1, r] * f21)^2 +
                (M[q, r + 1] * f12)^2 + (M[q + 1, r + 1] * f22)^2
        end
    end
    l11, l21, l12, l22 = L[r, r], L[r + 1, r], L[r, r + 1], L[r + 1, r + 1]
    @inbounds for t in lanes
        c, s = cg[t], sg[t]
        u11, u12 = c * l11 - s * l21, c * l12 - s * l22
        u21, u22 = s * l11 + c * l21, s * l12 + c * l22
        g11, g12, g21, g22 = u11 * c - u12 * s, u11 * s + u12 * c, u21 * c - u22 * s, u21 * s + u22 * c
        R[t, 1, r], R[t, 1, r + 1], R[t, 2, r], R[t, 2, r + 1] = g11, g12, g21, g22
        C[t, r, 1], C[t, r, 2], C[t, r + 1, 1], C[t, r + 1, 2] = g11, g12, g21, g22
        partials[t] += (M[r, r] * g11)^2 + (M[r + 1, r] * g21)^2 + (M[r, r + 1] * g12)^2 +
            (M[r + 1, r + 1] * g22)^2
    end
    return partials
end

# Full motif costs of the trials `lanes` at block b, written to `fulls`, bitwise those
# __motif_losses gives on each trial's rotated factor: W (the committed factor) outside
# rows and columns r, r + 1, the trial's entries R[t, :, :] and C[t, :, :] inside. The
# sums keep __motif_losses' column-major order over the nonzero mask positions `active`
# only (a zero weight adds +0 to a finite sum), one accumulator per trial, sixteen
# interleaved in registers: the trials share a pass instead of one latency-bound pass each.
function __greedy_batch_costs!(fulls, lanes, W, M, R, C, active, r)
    S = eltype(fulls)
    for chunk in Iterators.partition(lanes, 16)
        ls = ntuple(k -> chunk[min(k, length(chunk))], Val(16))   # a short chunk repeats its last lane
        acc = ntuple(_ -> zero(S), Val(16))
        @inbounds for p in active
            i, j = p[1], p[2]
            m = M[i, j]
            if j == r || j == r + 1
                terms = ntuple(k -> @inbounds((m * C[ls[k], i, j - r + 1])^2), Val(16))
            elseif i == r || i == r + 1
                terms = ntuple(k -> @inbounds((m * R[ls[k], i - r + 1, j])^2), Val(16))
            else
                term = (m * W[i, j])^2
                terms = ntuple(_ -> term, Val(16))
            end
            acc = map(+, acc, terms)
        end
        for k in eachindex(chunk)
            fulls[chunk[k]] = acc[k]
        end
    end
    return fulls
end

# Lower-order block sizes and the lower start rows of the complex blocks for the
# labels in upper position order; size_of[k] is the size of lower block ID k.
function __greedy_layout(labels, size_of)
    sizes = size_of[reverse(labels)]
    rows = cumsum([1; sizes[1:(end - 1)]])
    return sizes, rows[sizes .== 2]
end

__greedy_upper_rows(labels, size_of) = cumsum([1; size_of[labels[1:(end - 1)]]])

function __greedy_block_restart(index, A, M, base_T, base_Q, size_of, initial_order, grid,
        max_sweeps, max_angle_sweeps; neighborhood, reorder! = __greedy_trexc!, incremental = true,
        trace = nothing)
    n, m = size(A, 1), length(size_of)
    T, Q, labels, order = copy(base_T), copy(base_Q), collect(m:-1:1), copy(initial_order)
    lower = n:-1:1
    angle_evaluations = 0
    angle_pass_cap_stops = 0   # every angular search (initial and candidates) that ended at its pass cap
    score(T, labels) = begin
        result = __greedy_angles(T[lower, lower], M, last(__greedy_layout(labels, size_of)), grid,
            max_angle_sweeps; incremental, trace)
        angle_evaluations += result.evaluations
        angle_pass_cap_stops += result.stop === :angle_pass_cap
        result
    end
    # The record of a paired state plus the block fields; `current` (the angle state)
    # is nothing when no angle optimization ran (an initial-reorder failure).
    finish(T, Q, labels, order, current, initial_zero, initial_loss, sweeps, evaluations, swaps, history,
            stop, failure; eligible = true) = begin
        rotation = current === nothing ? nothing : __greedy_rotations(current.rows, current.angles, eltype(A))
        record = __greedy_record(index, A, M, T, Q, initial_order, order, initial_loss, sweeps,
            evaluations, swaps, history, stop, failure; neighborhood, eligible, rotation, audit = true)
        merge(record, (; block_sizes = first(__greedy_layout(labels, size_of)),
            angles = current === nothing ? Float64[] : current.angles,
            rotation_rows = current === nothing ? Int[] : current.rows,
            angle_passes = current === nothing ? 0 : current.passes,
            angle_stop = current === nothing ? :not_run : current.stop, angle_evaluations, angle_pass_cap_stops,
            initial_zero_angle_motif_loss = initial_zero,
            determinant = record.Q === nothing ? nothing : det(record.Q)))
    end
    # Initial order: move each lower block ID to its upper position, as the scalar
    # restart does, re-reading the block sizes after every move.
    for (to, label) in enumerate(reverse(order))
        from = findfirst(==(label), labels)
        from == to && continue
        rows = __greedy_upper_rows(labels, size_of)
        info = reorder!(T, Q, rows[from], rows[to])
        insert!(labels, to, popat!(labels, from))
        if info !== nothing || __greedy_block_sizes(T) != size_of[labels]
            failure = (kind = info === nothing ? :initial_block_change : :lapack_initial_reorder,
                info = info, from = from, to = to, observed_sizes = __greedy_block_sizes(T))
            return finish(T, Q, labels, reverse(labels), nothing, nothing, nothing, 0, 0, Int[], Float64[],
                :initial_reorder_failure, failure; eligible = false)
        end
    end
    current = score(T, labels)
    initial_zero, initial_loss = current.zero_cost, current.cost
    adjacent = neighborhood === :adjacent_swaps
    moves = __greedy_moves(neighborhood, m)
    history, swaps = [initial_loss], adjacent ? Int[] : Vector{Int}[]
    if !all(isfinite, T) || !all(isfinite, Q) || !isfinite(initial_loss)
        return finish(T, Q, labels, order, current, initial_zero, initial_loss, 0, 0, swaps, history,
            :nonfinite_initial_loss, (kind = :nonfinite_initial,); eligible = false)
    end
    # An incomplete initial angular search ends the restart at its last finite state.
    if current.stop == :nonfinite_angle_cost
        return finish(T, Q, labels, order, current, initial_zero, initial_loss, 0, 0, swaps, history,
            :incomplete_angular_search, (; kind = :nonfinite_angle_cost, phase = :initial, current.failure...))
    end
    sweeps, evaluations = 0, 0
    stop, failure = :max_sweeps, nothing
    for sweep in 1:max_sweeps
        sweeps = sweep
        best = nothing
        for (p, q) in moves
            # Lower positions p < q are upper positions a = m - q + 1 < b = m - p + 1: move
            # upper b up to a, then the block now at a + 1 (originally at a) down to b, with
            # row offsets recomputed from the current labels and the block sizes re-read
            # after each move. For q = p + 1 the second move is empty.
            a, b = m - q + 1, m - p + 1
            move = adjacent ? (; swap = p) : (; pair = [p, q])
            cT, cQ, cl = copy(T), copy(Q), copy(labels)
            info, sizes_kept = nothing, true
            for (from, to) in (b > a + 1 ? ((b, a), (a + 1, b)) : ((b, a),))
                rows = __greedy_upper_rows(cl, size_of)
                info = reorder!(cT, cQ, rows[from], rows[to])
                insert!(cl, to, popat!(cl, from))
                info === nothing || break
                sizes_kept = __greedy_block_sizes(cT) == size_of[cl]
                sizes_kept || break
            end
            evaluations += 1
            if info !== nothing
                failure = (; kind = :lapack_neighbor, info = info, sweep = sweep, move...)
                break
            elseif !sizes_kept
                failure = (; kind = :block_structure_changed, sweep = sweep, move...)
                break
            end
            candidate = score(cT, cl)
            if !all(isfinite, cT) || !all(isfinite, cQ) || !isfinite(candidate.cost)
                failure = (; kind = :nonfinite_neighbor, sweep = sweep, move...)
                break
            elseif candidate.stop == :nonfinite_angle_cost
                failure = (; kind = :nonfinite_angle_cost, phase = :neighbor, sweep, move...,
                    candidate.failure...)
                break
            end
            if candidate.cost < (best === nothing ? current.cost : best.state.cost)
                best = (T = cT, Q = cQ, labels = cl, state = candidate, move = (p, q))
            end
        end
        if failure !== nothing
            stop = :incomplete_neighborhood
            break
        elseif best === nothing
            stop = :no_improvement
            break
        end
        T, Q, labels, current = best.T, best.Q, best.labels, best.state
        p, q = best.move
        order[p], order[q] = order[q], order[p]
        push!(swaps, adjacent ? p : [p, q])
        push!(history, current.cost)
    end
    return finish(T, Q, labels, order, current, initial_zero, initial_loss, sweeps, evaluations, swaps,
        history, stop, failure)
end

__greedy_profile(grid, max_sweeps, max_angle_sweeps) = (; initialization = :zero_angles,
    angle_grid = copy(grid), max_sweeps, max_angle_sweeps,
    interpretation = "canonical LAPACK factors reordered by trexc with separate lower-coordinate " *
        "rotations; zero-start cyclic coordinate angle passes over the ordered grid; no global angular optimum")

"""
    __greedy_blocks(A, M, U, Z, orders, grid, max_sweeps, max_angle_sweeps;
                    neighborhood, reorder!, incremental, trace)

Private core from a supplied canonical pair (U, Z) of A, so exact witnesses can be
checked independently of LAPACK's gauge. Validates the pair, derives the block
structure from U, requires a distinct spectrum (library `eigvals` of each block) and
validates the orders against the block count. `reorder!` replaces `__greedy_trexc!`
in tests of failed or splitting reorders. `incremental = false` runs the full-cost
angle search (see `__greedy_angles`), the reference for the incremental default;
`trace`, when a vector, collects every angular decision of every restart in order.
"""
function __greedy_blocks(A, M, U, Z, orders, grid, max_sweeps, max_angle_sweeps;
        neighborhood, reorder! = __greedy_trexc!, incremental = true, trace = nothing)
    sizes = __greedy_canonical(A, U, Z)
    m = length(sizes)
    starts = __greedy_orders(orders, m; name = "block_orders")
    rows = cumsum([1; sizes[1:(end - 1)]])
    spectrum = reduce(vcat, [complex.(LinearAlgebra.eigvals(U[r:(r + s - 1), r:(r + s - 1)]))
                             for (r, s) in zip(rows, sizes)])
    __greedy_distinct(spectrum) || throw(ArgumentError(
        "greedy_schur_blocks requires distinct returned Schur eigenvalues"))
    records = map(enumerate(starts)) do (index, order)
        if all(==(1), sizes)
            r = __greedy_restart(index, A, M, U, Z, order, max_sweeps; neighborhood, audit = true)
            merge(r, __greedy_plain_fields(r, ones(Int, m), :no_complex_blocks))
        else
            __greedy_block_restart(index, A, M, U, Z, reverse(sizes), order, grid, max_sweeps,
                max_angle_sweeps; neighborhood, reorder!, incremental, trace)
        end
    end
    valid = [i for i in eachindex(records) if records[i].valid]
    selected = isempty(valid) ? nothing : valid[argmin([records[i].factor_motif_loss for i in valid])]
    return (status = selected === nothing ? :all_failed : :ok, selected = selected, restarts = records,
        profile = __greedy_profile(grid, max_sweeps, max_angle_sweeps))
end
