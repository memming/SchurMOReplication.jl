# BestSplit and Blockify (Appendix B.2, Algorithms 2-3 of arXiv:2612.02840v1). The
# split objective is `fit_motif` with lambda = 0 and the binary mask covering both
# cross rectangles of a cut (the paper's M_k^mod): exactly B.2's pure off-block loss,
# labelled :mask_only_B2 (how the lambda = 1.0 of the paper's Table D3 applies to it
# remains unresolved).
# `split_loss` names the quantity compared across ascending legal cuts and tested for
# acceptance: :size_normalized (the paper's Algorithms 2-3: the size-normalized
# relative off-block loss n^2/(2k(n-k)) * ||M_k^mod .* B||_F^2 / ||B||_F^2 for both)
# or :raw (raw off-block energy, and its fraction of the node energy for acceptance;
# an earlier rule of this implementation). Strict improvement keeps the
# first exact tie. A cut with no valid restart keeps its failures and makes the
# comparison incomplete; only no valid cut at all is a failed node. All starts are
# explicit; nothing is drawn here.

# Binary m x m mask with ones on both cross rectangles of the cut after row/column k.
__split_mask(m, k) = [((i <= k) != (j <= k)) ? 1.0 : 0.0 for i in 1:m, j in 1:m]

# Snapshot and validate (SO(m)) the starts of every legal cut before any fit; extra
# keys are ignored. Restart counts are positive and equal across cuts.
function __split_starts(starts_by_split, cuts, m, solver)
    starts_by_split isa AbstractDict || throw(ArgumentError("starts must be a dictionary from cut to starts"))
    absent = [k for k in cuts if !haskey(starts_by_split, k)]
    isempty(absent) || throw(ArgumentError("starts lack legal cuts $absent (legal cuts $cuts)"))
    owned = Dict(k => __validated_starts(starts_by_split[k], m, solver.orthogonality_tol) for k in cuts)
    length(unique(length(owned[k]) for k in cuts)) == 1 || throw(ArgumentError(
        "legal cuts must share one restart count"))
    return owned
end

# Losses of one valid cut k of an m x m node from its selected restart's raw off-block
# energy `raw` and total energy `energy = sum(abs2, B*)`: the raw fraction and the
# size-normalized relative loss m^2 / (2k(m-k)) * raw / energy, i.e. the mean squared
# off-block entry over the mean squared entry. Both are `nothing` at zero energy.
# Dividing first keeps a raw loss near floatmax from overflowing in the product.
function __cut_losses(m, k, raw, energy)
    iszero(energy) && return (; loss = raw, fraction = nothing, normalized_loss = nothing)
    fraction = raw / energy
    return (; loss = raw, fraction, normalized_loss = fraction * (m^2 / (2 * k * (m - k))))
end

# Algorithm 2's cut comparison on stored losses only (no fits): the smallest raw loss
# (:raw) or normalized loss (:size_normalized) among valid cuts in ascending order.
function __best_cut(candidates, split_loss)
    key = split_loss === :raw ? :loss : :normalized_loss
    best = nothing
    for c in candidates
        c.valid && (best === nothing || c[key] < best[key]) && (best = c)   # strict: first exact tie kept
    end
    return best
end

# Algorithm 2 on owned starts: one fit per legal cut, every restart kept. Within a cut
# the restart is still `fit_motif`'s lowest raw loss; `sum(abs2, B*)` equals the node
# energy for every restart up to rounding. Under :size_normalized a cut whose B* energy
# underflows to zero has no defined loss and counts as failed, like a cut with no valid
# restart. `fit_cut(k, mask, starts)`, when given, replaces the per-cut `fit_motif` call
# and must return the `MotifFit` that call would (a caching hook; see `blockify`).
function __best_split(A, cuts, owned, solver, split_loss; fit_cut = nothing)
    m = size(A, 1)
    candidates = map(cuts) do k
        fit = fit_cut === nothing ? fit_motif(A, __split_mask(m, k); lambda = 0.0, starts = owned[k], solver) :
            fit_cut(k, __split_mask(m, k), owned[k])
        record = selected_restart(fit)
        losses = record === nothing ? (; loss = nothing, fraction = nothing, normalized_loss = nothing) :
            __cut_losses(m, k, record.losses.total, sum(abs2, record.T))
        valid = record !== nothing && (split_loss === :raw || losses.normalized_loss !== nothing)
        (; cut = k, area = 2 * k * (m - k), fit, valid, losses...)
    end
    best = __best_cut(candidates, split_loss)
    failed_cuts = [c.cut for c in candidates if !c.valid]
    status = best === nothing ? :all_failed : isempty(failed_cuts) ? :complete : :incomplete
    record = best === nothing ? nothing : selected_restart(best.fit)
    loss = best === nothing ? nothing : split_loss === :raw ? best.loss : best.normalized_loss
    return (; status, cut = best === nothing ? nothing : best.cut, loss,
        Q = record === nothing ? nothing : record.Q, failed_cuts, candidates, objective = :mask_only_B2)
end

"""
    best_split(A; min_block_size, starts_by_split, solver, split_loss)

Algorithm 2 (BestSplit) on a square `A` with at least one legal cut
(`2 * min_block_size <= size(A, 1)`). For each cut `k` in `min_block_size:(m -
min_block_size)`, `fit_motif` with `lambda = 0` and the cross-rectangle mask runs every
start in `starts_by_split[k]` (an ordered collection of SO(m) bases; every legal cut is
required, other keys are ignored, and all are snapshotted and validated before the
first fit). `split_loss` selects the quantity compared across ascending cuts:
`:raw`, the selected raw off-block energy, or `:size_normalized`, the published
`m^2 / (2k(m-k)) * raw / sum(abs2, B*)` with `B*` the selected restart's `T`
(undefined, so an `ArgumentError`, for a zero-energy `A`). Strict improvement keeps
the first exact tie. Returns `(status, cut, loss, Q, failed_cuts, candidates,
objective)`: `status` is `:complete`, `:incomplete` (some cut had no valid restart; the
best valid cut is still returned, but the comparison is incomplete) or `:all_failed`;
`loss` is the compared quantity of the chosen cut. Each candidate keeps its cut, mask
area `2k(m-k)`, complete fit, validity, raw `loss`, raw `fraction` and
`normalized_loss` (all three `nothing` without a valid restart, the last two at zero
energy of `B*`, which makes the cut invalid under `:size_normalized`).
"""
function best_split(A::AbstractMatrix; min_block_size, starts_by_split, solver::SolverOptions, split_loss)
    m = size(A, 1)
    min_block_size isa Integer && min_block_size >= 1 && 2 * min_block_size <= m || throw(ArgumentError(
        "need integer min_block_size >= 1 with at least one legal cut (2 * min_block_size <= $m)"))
    split_loss in (:raw, :size_normalized) || throw(ArgumentError(
        "split_loss must be :raw or :size_normalized, got $(repr(split_loss))"))
    cuts = min_block_size:(m - min_block_size)
    MotifObjective(A, __split_mask(m, first(cuts)), 0.0)     # validates A before any fit
    split_loss === :size_normalized && iszero(sum(x -> abs2(Float64(x)), A)) && throw(ArgumentError(
        "the size-normalized loss is undefined (0/0) for a zero-energy input"))
    return __best_split(A, cuts, __split_starts(starts_by_split, cuts, m, solver), solver, split_loss)
end

"""
    __blockify_tree(evaluate_split, A, settings; path, depth, nodes)

Pure Algorithm 3 control flow (no fits): `evaluate_split(path, A_node)` returns a named
tuple with `status`, `cut`, `loss` and the node's split basis `Q`. Guards, in order:
depth (`depth >= max_depth`), size (`m < 2*min` for `:no_legal_cut`, `m < 2*min+1` for
`:at_most_one_cut`) and zero energy (undefined ratio, no fits). The acceptance
quantity `ratio` is `loss / sum(abs2, A_node)` for `split_loss = :raw` and the
size-normalized `loss` itself for `:size_normalized`; a split is accepted only when
`ratio < offblock_tol` (always for `Inf`). Accepted nodes recurse on the
transformed principal blocks, left (path suffix 1) before right (2). Returns
`(Q, boundaries)` and appends a depth-first history to `nodes`.
"""
function __blockify_tree(evaluate_split, A, s; path = (), depth = 0, nodes = Any[])
    m = size(A, 1)
    energy = sum(x -> abs2(Float64(x)), A)                   # Float64 first: no integer overflow
    leaf(reason; extra...) = (push!(nodes, (; path, depth, size = m, outcome = reason, extra...));
        (Matrix{eltype(A)}(I, m, m), Int[]))
    depth >= s.max_depth && return leaf(:max_depth)
    m < (s.size_guard === :at_most_one_cut ? 2 * s.min_block_size + 1 : 2 * s.min_block_size) &&
        return leaf(:size_guard)
    iszero(energy) && return leaf(:zero_input; ratio = nothing)
    split = evaluate_split(path, A)
    split.status === :all_failed && return leaf(:all_failed; split)
    ratio = s.split_loss === :raw ? split.loss / energy : split.loss
    ratio < s.offblock_tol || return leaf(:ratio_rejected; split, ratio)
    push!(nodes, (; path, depth, size = m, outcome = :split, split, ratio))
    k = split.cut
    B = split.Q' * (A * split.Q)
    Q1, b1 = __blockify_tree(evaluate_split, B[1:k, 1:k], s; path = (path..., 1), depth = depth + 1, nodes)
    Q2, b2 = __blockify_tree(evaluate_split, B[(k + 1):m, (k + 1):m], s; path = (path..., 2), depth = depth + 1, nodes)
    return split.Q * cat(Q1, Q2; dims = (1, 2)), [b1; k; b2 .+ k]
end

"""
    blockify(A; min_block_size, max_depth, offblock_tol, solver, starts_for_node, size_guard, split_loss,
             fit_cut = nothing)

Algorithm 3 (Blockify) with every keyword except the optional hook `fit_cut` required. Root depth is zero. At each node
the depth, size and zero-energy guards are checked, in that order, before
`starts_for_node(path, copy(A_node))` is called once; it returns a dictionary from cut
to ordered SO(m) starts (see `best_split`). `size_guard` is `:no_legal_cut` (stop when
`m < 2*min_block_size`, the published rule) or `:at_most_one_cut` (`m <
2*min_block_size + 1`). `split_loss` selects both the cut comparison (see
`best_split`) and the acceptance quantity: the raw loss over the node energy for
`:raw`, the size-normalized loss for `:size_normalized` (published setting with
`offblock_tol = 0.04`). A valid split is accepted only when that quantity is strictly
below `offblock_tol`; `offblock_tol = Inf` accepts every valid split, so the history
holds the full split tree. Accepted nodes recurse on the transformed principal blocks,
the full transform is recomputed and cross-block residuals are kept. Each terminal
block is then finalized with `lower_schur` and the final transform recomputed.

Returns `(Q, T, boundaries, blocks, determinant, nodes, incomplete_nodes,
failed_nodes, settings)`: the orthogonal basis (either determinant), the actual
`T = Q' * A * Q`, the cut positions between blocks, the block ranges, and the
depth-first node history with cuts, losses, acceptance quantities (`ratio`), every
candidate fit, failures and terminal reasons. Leaf-Schur exceptions and unexpected
errors propagate.

`fit_cut(path, k, A_node, mask, starts)` is an optional hook for callers that cache
restarts, such as our published-protocol runner: it replaces the per-cut call
`fit_motif(A_node, mask; lambda = 0, starts, solver)` and must return the `MotifFit`
that call would; `nothing` (the default) makes that call.
"""
function blockify(A::AbstractMatrix; min_block_size, max_depth, offblock_tol, solver::SolverOptions,
        starts_for_node, size_guard, split_loss, fit_cut = nothing)
    n = size(A, 1)
    n >= 1 && size(A, 2) == n || throw(ArgumentError("A must be square and nonempty"))
    min_block_size isa Integer && min_block_size >= 1 || throw(ArgumentError("min_block_size must be an integer >= 1"))
    max_depth isa Integer && max_depth >= 0 || throw(ArgumentError("max_depth must be an integer >= 0"))
    offblock_tol isa Real && offblock_tol > 0 || throw(ArgumentError(   # NaN fails; Inf is the full tree
        "offblock_tol must be positive (Inf accepts every valid split)"))
    size_guard in (:no_legal_cut, :at_most_one_cut) || throw(ArgumentError(
        "size_guard must be :no_legal_cut or :at_most_one_cut, got $(repr(size_guard))"))
    split_loss in (:raw, :size_normalized) || throw(ArgumentError(
        "split_loss must be :raw or :size_normalized, got $(repr(split_loss))"))
    MotifObjective(A, zeros(n, n), 0.0)                       # validates A before any fit
    settings = (; min_block_size, max_depth, offblock_tol, size_guard, split_loss, solver,
        objective = :mask_only_B2, root_depth = 0)
    evaluate(path, A_node) = begin
        m = size(A_node, 1)
        cuts = min_block_size:(m - min_block_size)
        __best_split(A_node, cuts, __split_starts(starts_for_node(path, copy(A_node)), cuts, m, solver), solver,
            split_loss; fit_cut = fit_cut === nothing ? nothing : (k, mask, starts) -> fit_cut(path, k, A_node, mask, starts))
    end
    nodes = Any[]
    Q_tree, boundaries = __blockify_tree(evaluate, Matrix(A), settings; nodes)
    T_tree = Q_tree' * (A * Q_tree)
    edges = [0; boundaries; n]
    blocks = [(edges[b] + 1):edges[b + 1] for b in 1:(length(edges) - 1)]
    Q_leaf = cat((lower_schur(T_tree[r, r]).Q for r in blocks)...; dims = (1, 2))
    Q = Q_tree * Q_leaf
    T = Q' * (A * Q)
    return (; Q, T, boundaries, blocks, determinant = det(Q), nodes,
        # Every evaluated comparison that was incomplete, whether its split was accepted
        # (:split) or rejected by the ratio (:ratio_rejected).
        incomplete_nodes = count(nd -> haskey(nd, :split) && nd.split.status === :incomplete, nodes),
        failed_nodes = count(nd -> nd.outcome === :all_failed, nodes), settings)
end
