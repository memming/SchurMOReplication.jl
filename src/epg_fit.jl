# fit_epg: the separate EPG objective of the paper's Sec. 5.2 and Appendix F
# (arXiv:2612.02840v1), fitted with the private restart driver of fit.jl, rounded with
# greedy_permutation, and selected by rounded off-band loss. No Schur penalty.

"""
    EPGObjective(A, mask, lambda_neg, lambda_sparse)

Validated objective of the paper's Appendix F over `Q` with `T = Q' * A * Q`:
`sum((mask .* T) .^ 2) + lambda_neg * sum(min.(T, 0) .^ 2) + lambda_sparse * sum(abs, Q)`.
Requires square finite real `A`, a finite nonnegative real `mask` of the same size,
and finite real `lambda_neg >= 0`, `lambda_sparse >= 0`. Zero weights are allowed
(for example smooth or zero-`A` controls); with `lambda_sparse > 0` the objective
is nonsmooth wherever an entry of `Q` is zero.
"""
struct EPGObjective{TA <: AbstractMatrix, TM <: AbstractMatrix, TN <: Real, TS <: Real}
    A::TA
    mask::TM
    lambda_neg::TN
    lambda_sparse::TS
    function EPGObjective(A::TA, mask::TM, lambda_neg, lambda_sparse) where {
            TA <: AbstractMatrix, TM <: AbstractMatrix}
        eltype(A) <: Real || throw(ArgumentError(
            "A must have real entries, got element type $(eltype(A))"))
        eltype(mask) <: Real || throw(ArgumentError(
            "mask must have real entries, got element type $(eltype(mask))"))
        size(A, 1) == size(A, 2) || throw(ArgumentError("A must be square, got size $(size(A))"))
        size(mask) == size(A) || throw(ArgumentError(
            "mask must have the size of A $(size(A)), got $(size(mask))"))
        all(isfinite, A) || throw(ArgumentError("A must have only finite entries"))
        all(isfinite, mask) || throw(ArgumentError("mask must have only finite entries"))
        all(>=(0), mask) || throw(ArgumentError("mask entries must be nonnegative"))
        for (name, weight) in (("lambda_neg", lambda_neg), ("lambda_sparse", lambda_sparse))
            weight isa Real && isfinite(weight) && weight >= 0 || throw(ArgumentError(
                "$name must be a finite nonnegative real number, got $weight"))
        end
        return new{TA, TM, typeof(lambda_neg), typeof(lambda_sparse)}(A, mask, lambda_neg,
            lambda_sparse)
    end
end

"""
    epg_losses(A, M, lambda_neg, lambda_sparse, Q)

Components of the Appendix F objective at `Q`, with `T = Q' * A * Q`:
`band = sum((M .* T) .^ 2)` (mask weights squared, as in `motif_losses`),
`negative = sum(min.(T, 0) .^ 2)`, `sparsity = sum(abs, Q)`, and
`total = band + lambda_neg * negative + lambda_sparse * sparsity`.
Evaluated as written for any square `Q`; orthogonality is not checked here.
`M` and `Q` must have the size of `A`.
"""
function epg_losses(A, M, lambda_neg, lambda_sparse, Q)
    __check_evaluation_sizes(A, M, Q)
    return __epg_losses(Q' * (A * Q), Q, M, lambda_neg, lambda_sparse)
end

function __epg_losses(T, Q, M, lambda_neg, lambda_sparse)
    band = zero(eltype(T))
    negative = zero(eltype(T))
    for j in axes(T, 2), i in axes(T, 1)
        t = T[i, j]
        band += (M[i, j] * t)^2
        negative += min(t, zero(t))^2
    end
    sparsity = sum(abs, Q)
    return (band = band, negative = negative, sparsity = sparsity,
        total = band + lambda_neg * negative + lambda_sparse * sparsity)
end

# dL/dT of the smooth terms: 2 * (m * (m * t) + lambda_neg * min(t, 0)), evaluated
# like the motif kernel so a huge weight times a zero entry gives 0, not NaN.
function __epg_gradient_wrt_T!(GT, T, M, lambda_neg)
    for j in axes(T, 2), i in axes(T, 1)
        t = T[i, j]
        m = float(M[i, j])
        GT[i, j] = 2 * (m * (m * t) + lambda_neg * min(t, zero(t)))
    end
    return GT
end

"""
    epg_egrad(A, M, lambda_neg, lambda_sparse, Q)

Ambient gradient of `epg_losses(...).total` with respect to `Q`:
`A * Q * G_T' + A' * Q * G_T + lambda_sparse * sign.(Q)`. The last term is a chosen
subgradient of `sum(abs, Q)` with `sign(0) = 0`; at a zero entry of `Q` it is not a
derivative, and its directional slope can differ from the one-sided derivative.
`M` and `Q` must have the size of `A`.
"""
function epg_egrad(A, M, lambda_neg, lambda_sparse, Q)
    __check_evaluation_sizes(A, M, Q)
    AQ = A * Q
    T = Q' * AQ
    GT = __epg_gradient_wrt_T!(similar(T), T, M, lambda_neg)
    return AQ * GT' + A' * (Q * GT) + lambda_sparse * sign.(Q)
end

# Allocation-free kernels on the shared per-restart buffers (MotifWorkspace), using
# its forward and pullback products (motif.jl).
function __epg_cost!(workspace::MotifWorkspace, A, M, lambda_neg, lambda_sparse, Q)
    __similarity!(workspace, A, Q)
    workspace.cost_evaluations[] += 1
    return __epg_losses(workspace.T, Q, M, lambda_neg, lambda_sparse).total
end

# Writes the ambient gradient into G (G must not alias Q or a workspace buffer).
function __epg_egrad!(G, workspace::MotifWorkspace, A, M, lambda_neg, lambda_sparse, Q)
    __similarity!(workspace, A, Q)
    __epg_gradient_wrt_T!(workspace.GT, workspace.T, M, lambda_neg)
    __pullback!(G, workspace, A, Q)
    G .+= lambda_sparse .* sign.(Q)
    workspace.gradient_evaluations[] += 1
    return G
end

# EPG objective methods of the private driver interface (fit.jl).
__nonsmooth(o::EPGObjective) = o.lambda_sparse > 0
__workspace(::EPGObjective, Q) = MotifWorkspace(Q)
__cost!(workspace, o::EPGObjective, Q) =
    __epg_cost!(workspace, o.A, o.mask, o.lambda_neg, o.lambda_sparse, Q)
__egrad!(G, workspace, o::EPGObjective, Q) =
    __epg_egrad!(G, workspace, o.A, o.mask, o.lambda_neg, o.lambda_sparse, Q)
__endpoint_losses(o::EPGObjective, T, Q) =
    __epg_losses(T, Q, o.mask, o.lambda_neg, o.lambda_sparse)
__egrad(o::EPGObjective, Q) = epg_egrad(o.A, o.mask, o.lambda_neg, o.lambda_sparse, Q)

"""
    EPGEndpoint

Per-restart rounding and certification record of `fit_epg`:

  - `certification`: `:numerical_failure` for a named numerical failure;
    otherwise `:stopped_uncertified` when the objective is nonsmooth
    (`lambda_sparse > 0`), whatever stop fired, including `:gradient_tol`; or
    `:smooth_stop` for a smooth objective, which is still no optimality
    certificate;
  - `valid`: copy of the restart record's `valid`;
  - `permutation`: `greedy_permutation(Q)` for a valid endpoint, else `nothing`;
  - `rounded_offband`: `sum((mask .* A[p, p]) .^ 2)` for that permutation, else `NaN`;
  - `rounded_finite`: whether `rounded_offband` is finite;
  - `eligible = valid && rounded_finite`: only eligible endpoints can be selected.
"""
struct EPGEndpoint
    certification::Symbol
    valid::Bool
    permutation::Union{Vector{Int}, Nothing}
    rounded_offband::Float64
    rounded_finite::Bool
    eligible::Bool
end

"""
    EPGFit

Result of `fit_epg`: `status` (`:ok` or `:all_failed`), the `selected` restart index
(or `nothing`), the raw `restarts` (`RestartRecord`s with `losses = (band, negative,
sparsity, total)`), one `EPGEndpoint` per restart in `endpoints`, the `objective`,
the `solver` options, `nonsmooth` (`lambda_sparse > 0`), and
`subgradient_convention = :sign_zero_is_zero`. With a nonsmooth objective the
`gradient_norm` of each record is the norm of the projected chosen subgradient, not
a stationarity measure.
"""
struct EPGFit{R <: RestartRecord, O <: EPGObjective, S <: SolverOptions}
    status::Symbol
    selected::Union{Int, Nothing}
    restarts::Vector{R}
    endpoints::Vector{EPGEndpoint}
    objective::O
    solver::S
    nonsmooth::Bool
    subgradient_convention::Symbol
end

selected_restart(fit::EPGFit) = fit.selected === nothing ? nothing : fit.restarts[fit.selected]

"""
    select_lowest_rounded_loss(endpoints)

Index of the eligible endpoint (`valid` and `rounded_finite`) with the lowest
`rounded_offband`, ties going to the lower index; `nothing` if none is eligible.
Uses neither the continuous loss nor any anatomical ordering.
"""
function select_lowest_rounded_loss(endpoints)
    best = nothing
    for (k, endpoint) in enumerate(endpoints)
        endpoint.eligible || continue
        if best === nothing || endpoint.rounded_offband < endpoints[best].rounded_offband
            best = k
        end
    end
    return best
end

function __epg_endpoint(objective::EPGObjective, record, nonsmooth)
    # The shared three-way rule (fit.jl), over the NUMERICAL_FAILURE_STOPS whitelist.
    certification = __certification(record, nonsmooth)
    record.valid || return EPGEndpoint(certification, false, nothing, NaN, false, false)
    p = greedy_permutation(record.Q)
    B = objective.A[p, p]
    # Convert each operand to Float64 BEFORE multiplying and squaring, matching the
    # Float64 fitted objective: integer A or mask entries must not overflow.
    rounded = 0.0
    for j in axes(B, 2), i in axes(B, 1)
        rounded += (Float64(objective.mask[i, j]) * Float64(B[i, j]))^2
    end
    return EPGEndpoint(certification, true, p, rounded, isfinite(rounded), isfinite(rounded))
end

"""
    fit_epg(A, mask; lambda_neg, lambda_sparse, starts, solver = SolverOptions())

Fit the EPG objective of the paper's Appendix F (see `epg_losses`) over `SO(n)` from
each explicit start, with the same validated, copied starts, Riemannian conjugate
gradient, failure records and RNG contract as `fit_motif`. Every valid endpoint is
rounded with `greedy_permutation`; the restart with the lowest rounded off-band loss
`sum((mask .* A[p, p]) .^ 2)` is selected (`select_lowest_rounded_loss`). Anatomy
plays no part in selection. As in `fit_motif`, the stored `objective` owns copies of `A`
and `mask`, shared by the restarts.

The weights have no defaults. The paper's Table F1 reports `lambda_neg = 0.25`,
`lambda_sparse = 0.75`, `circular_band_mask(46, 4)`, 50 restarts, a CG cap of 25,000
iterations and gradient threshold 1e-8. `SolverOptions()` defaults are generic (its
`max_iterations = 10_000` is the chain setting); an EPG experiment must pass
`max_iterations = 25_000` explicitly. No default here is claimed to match the
paper's optimizer, whose line search and time or evaluation caps are not stated.

The sparsity term uses the subgradient `sign(0) = 0`. When `lambda_sparse > 0`,
every solver stop except a named numerical failure (`:numerical_failure`) is reported
as `:stopped_uncertified` in `endpoints`; finite
valid endpoints remain selectable.
"""
function fit_epg(A, mask; lambda_neg, lambda_sparse, starts, solver::SolverOptions = SolverOptions())
    objective = EPGObjective(copy(A), copy(mask), lambda_neg, lambda_sparse)   # owned snapshot
    records = __fit_restarts(objective, starts, solver)
    nonsmooth = __nonsmooth(objective)
    endpoints = [__epg_endpoint(objective, record, nonsmooth) for record in records]
    selected = select_lowest_rounded_loss(endpoints)
    status = selected === nothing ? :all_failed : :ok
    return EPGFit(status, selected, records, endpoints, objective, solver, nonsmooth,
        :sign_zero_is_zero)
end
