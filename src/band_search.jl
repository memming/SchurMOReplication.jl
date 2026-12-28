# BandSearch (Appendix B.1, Algorithm 1 of arXiv:2612.02840v1).
# For width beta the banded objective is the existing combined loss over SO(n),
#     L^beta(Q) = lambda * L_Schur(Q) + (1 - lambda) * ||band_mask(n, beta) .* (Q'AQ)||_F^2,
# with the real Schur penalty. A width works when at least `require_successes` valid
# restart endpoints have L^beta <= loss_tol. Two labelled traversals:
#   :source_trace       Algorithm 1 as written: beta = beta_min, sentinel lo = 0,
#                       doubling while beta <= beta_max (which can skip beta_max), then
#                       bisection; queries below beta_min when beta_min works at once.
#   :boundary_repaired  sentinel lo = beta_min - 1, and an unvisited beta_max is
#                       evaluated once when doubling passes it.
# Neither evaluates width 0 or repeats a width. Finite-restart decisions need not be
# monotone in beta: the result is a searched successful width, not a minimality proof.

# Widths the traversal may visit; the lower sentinel is one below the first.
function __band_required_widths(traversal, beta_min, beta_max)
    traversal === :source_trace && return 1:beta_max
    traversal === :boundary_repaired && return beta_min:beta_max
    throw(ArgumentError("traversal must be :source_trace or :boundary_repaired, got $(repr(traversal))"))
end

# Widths the traversal returns under some decision map. Any width it can return is
# returned under the monotone map `works = beta >= w`, whose bisection keeps
# lo < w <= hi once w is bracketed, so the returnable widths are exactly those that
# map's trace returns. Under :source_trace with beta_min = 1 this is
# 1:2^floor(log2(beta_max)) (n = 25, beta_max = 12: widths 9-12 are never returned);
# under :boundary_repaired it is beta_min:beta_max.
__band_returnable_widths(beta_min, beta_max, traversal) =
    [w for w in __band_required_widths(traversal, beta_min, beta_max)
     if __band_trace(beta -> (; works = beta >= w), beta_min, beta_max, traversal).hi == w]

"""
    __band_trace(evaluate, beta_min, beta_max, traversal)

Pure BandSearch controller. `evaluate(beta)` returns a named tuple with a Bool
`works` (and any further fields). Returns `(hi, evaluations)`: the accepted width
(`nothing` if none worked) and one ordered entry per evaluation, holding `phase`
(`:warmup`, `:upper_endpoint` or `:bisection`), `beta`, the brackets `lo_before`,
`hi_before`, `lo_after`, `hi_after`, and the evaluation's own fields.
"""
function __band_trace(evaluate, beta_min, beta_max, traversal)
    lo = first(__band_required_widths(traversal, beta_min, beta_max)) - 1
    hi = nothing
    evaluations = []
    function visit!(phase, beta)
        any(e -> e.beta == beta, evaluations) && error("BandSearch revisited width $beta")
        outcome = evaluate(beta)
        lo_before, hi_before = lo, hi
        outcome.works ? (hi = beta) : (lo = beta)
        push!(evaluations, (; phase, beta, lo_before, hi_before, lo_after = lo, hi_after = hi, outcome...))
        return outcome.works
    end
    beta = beta_min
    while beta <= beta_max                       # exponential warm-up
        visit!(:warmup, beta) && break
        beta *= 2
    end
    if hi === nothing && traversal === :boundary_repaired && !any(e -> e.beta == beta_max, evaluations)
        visit!(:upper_endpoint, beta_max)
    end
    if hi !== nothing
        while hi - lo > 1                        # bisection; the midpoint is >= lo + 1
            visit!(:bisection, fld(hi + lo, 2))
        end
    end
    return (; hi, evaluations = identity.(evaluations))
end

# One width's decision from its restart records: valid endpoints with total loss
# <= loss_tol (or, given `succeeds`, with succeeds(beta, record) true) are successes; a
# width with no valid endpoint has zero successes. `successful_restarts` holds the
# successes' positions in `records`; the test runs once per valid record.
function __band_outcome(records, loss_tol, require_successes, succeeds = nothing, beta = nothing)
    valid_count = count(r -> r.valid, records)
    successful_restarts = findall(r -> r.valid && (succeeds === nothing ? r.losses.total <= loss_tol : succeeds(beta, r)), records)
    success_count = length(successful_restarts)
    return (; works = success_count >= require_successes, success_count, valid_count, successful_restarts)
end

__band_status(hi, evaluations) =
    hi !== nothing ? :ok : any(e -> e.valid_count > 0, evaluations) ? :search_failed : :all_failed

"""
    band_search(A; beta_min, beta_max, loss_tol, lambda, solver, starts_by_width,
                require_successes, traversal, fit_width = nothing, succeeds = nothing)

Minimal banded-width search (paper Appendix B.1, Algorithm 1) over the existing
real-penalty `fit_motif` with `band_mask(n, beta)`. Every keyword except the optional
hooks `fit_width` and `succeeds` is required.

  - `A`: real square, `n >= 2`; `1 <= beta_min <= beta_max <= n - 1`.
  - `loss_tol`: finite, `>= 0`, on the combined loss `L^beta` (absolute, in units of
    `A^2`). `band_score_loss_tol(A, 0.995)` binds it to the paper's motif score
    threshold 0.995 at `lambda = 1/2` (our reading: the paper states a score, not a
    loss).
  - `starts_by_width`: an `AbstractDict` from width to an ordered collection of
    explicit SO(n) starts. Required widths are `1:beta_max` for `:source_trace` and
    `beta_min:beta_max` for `:boundary_repaired`; other keys are ignored. Restart
    counts may differ between required widths (the paper's protocol: 2 per width
    while bracketing, 5 while bisecting; with `beta_min = 1` the `:source_trace`
    warm-up visits only powers of two and bisection only other widths, so these
    counts are a function of the width). `1 <= require_successes <=` the smallest
    required count. All required collections are validated before the first solve.
    No starts are generated; no RNG is used.
  - `traversal`: `:source_trace` (Algorithm 1 as written, including a skipped
    `beta_max` and queries below `beta_min`) or `:boundary_repaired`.

Every supplied restart runs at each visited width; selection within a width is
`fit_motif`'s lowest valid final loss. Returns `(status, beta, fit, evaluations,
settings)`: `status` is `:ok`, `:search_failed` (no width worked but some endpoint
was valid) or `:all_failed` (no valid endpoint at any visited width); `beta` and
`fit` (the accepted entry's `MotifFit`) are `nothing` unless `:ok`. `evaluations`
is the full ordered history (see `__band_trace`), each entry with `works`,
`success_count`, `valid_count`, `successful_restarts` (the indices into `fit.restarts`
of the restarts that passed the success test) and its complete `fit`. With `succeeds`,
the selected restart need not be among them. `settings.restarts` is the
common restart count, or `nothing` when required widths differ;
`settings.restarts_by_width` always maps each required width, as a string key, to its
count. `settings.returnable_widths` lists the widths this traversal can return for
some decisions; a width outside it is never returned, whatever the fits.

`fit_width(beta, starts)` is an optional hook for callers that cache restarts,
such as our published-protocol runner: it replaces the per-width call
`fit_motif(A, band_mask(n, beta); lambda, starts, solver, schur_penalty = RealSchurPenalty())`
and must return the `MotifFit` that call would; `nothing` (the default) makes that call.

`succeeds(beta, record)` is an optional success test: when given, a valid restart
endpoint of width `beta` is a success when it returns `true`, in place of the loss test
(`loss_tol` is still validated); `nothing` (the default) keeps the loss test. The
published-protocol runner passes the motif score against the true support, our
reading of the success test of the paper's Table D2.
"""
function band_search(A; beta_min, beta_max, loss_tol, lambda, solver::SolverOptions,
        starts_by_width::AbstractDict, require_successes, traversal, fit_width = nothing, succeeds = nothing)
    n = size(A, 1)
    ndims(A) == 2 && size(A, 2) == n && n >= 2 || throw(ArgumentError(
        "A must be square with n >= 2, got size $(size(A))"))
    beta_min isa Integer && beta_max isa Integer && 1 <= beta_min <= beta_max <= n - 1 ||
        throw(ArgumentError("need integer widths 1 <= beta_min <= beta_max <= n - 1 = $(n - 1), " *
            "got beta_min = $beta_min, beta_max = $beta_max"))
    loss_tol isa Real && isfinite(loss_tol) && loss_tol >= 0 || throw(ArgumentError(
        "loss_tol must be finite and nonnegative, got $loss_tol"))
    required = __band_required_widths(traversal, beta_min, beta_max)
    absent = [beta for beta in required if !haskey(starts_by_width, beta)]
    isempty(absent) || throw(ArgumentError(
        "starts_by_width lacks widths $absent; $traversal requires $required"))
    restarts_by_width = Dict(string(beta) => length(starts_by_width[beta]) for beta in required)
    counts = unique(values(restarts_by_width))
    restarts = length(counts) == 1 ? only(counts) : nothing
    fewest = minimum(counts)
    require_successes isa Integer && 1 <= require_successes <= fewest || throw(ArgumentError(
        "require_successes must satisfy 1 <= require_successes <= $fewest (the smallest required " *
        "restart count), got $require_successes"))
    # Pre-solve snapshot: the validated copies are the starts every fit uses, so the
    # caller's collections are iterated once (a lazy generator cannot yield new bases).
    owned_starts = Dict(beta => __validated_starts(starts_by_width[beta], n, solver.orthogonality_tol)
                        for beta in required)
    MotifObjective(A, band_mask(n, beta_min), lambda)   # validates A and lambda before any solve

    evaluate(beta) = begin
        fit = fit_width === nothing ? fit_motif(A, band_mask(n, beta); lambda, starts = owned_starts[beta], solver,
            schur_penalty = RealSchurPenalty()) : fit_width(beta, owned_starts[beta])
        (; __band_outcome(fit.restarts, loss_tol, require_successes, succeeds, beta)..., fit)
    end
    trace = __band_trace(evaluate, beta_min, beta_max, traversal)
    fit = trace.hi === nothing ? nothing : only(e for e in trace.evaluations if e.beta == trace.hi).fit
    settings = (; traversal, beta_min, beta_max, required_widths = required, loss_tol, lambda,
        require_successes, restarts, restarts_by_width,
        returnable_widths = __band_returnable_widths(beta_min, beta_max, traversal),
        solver, schur_penalty = RealSchurPenalty(),
        frobenius_squared = sum(x -> abs2(Float64(x)), A))   # Float64 first: no Int64 or Float32 overflow
    return (; status = __band_status(trace.hi, trace.evaluations), beta = trace.hi, fit,
        evaluations = trace.evaluations, settings)
end

"""
    band_score_loss_tol(A, score)

Loss threshold `(1/2) * (1 - score) * norm(A)^2`, the squared norm accumulated in
Float64 as `settings.frobenius_squared` is. At `lambda = 1/2` with the real Schur
penalty, `L^beta(Q)` is half the energy of `T = Q' * A * Q` outside the diagonal and
the first `beta` subdiagonals, so for orthogonal `Q` the test
`L^beta(Q) <= band_score_loss_tol(A, score)` holds, in exact arithmetic, if and only
if that band carries at least the fraction `score` of `norm(A)^2`. The paper's threshold is
`score = 0.995`. At other weights this is not a score test. A matrix with zero
energy has no band score (`motif_score` returns `missing`) and throws an
`ArgumentError`.
"""
function band_score_loss_tol(A, score)
    energy = sum(x -> abs2(Float64(x)), A)
    energy > 0 || throw(ArgumentError("the band score needs a matrix with nonzero energy, got norm(A)^2 = $energy"))
    return 0.5 * (1 - score) * energy
end
