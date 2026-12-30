# fit_motif and the private restart driver shared with fit_epg (epg_fit.jl) and
# fit_entry_l1 (entry_l1.jl).
# The driver is generic over concrete objectives through private methods:
#   __workspace(o, Q), __cost!(ws, o, Q), __egrad!(G, ws, o, Q),
#   __endpoint_losses(o, T, Q), __egrad(o, Q), __nonsmooth(o).
# It stays private; no exported generic fitting framework.
# Contract:
#   - explicit ordered starts, validated and copied before any solve;
#   - one Manopt CG solve per start (per stage of fit_entry_l1's continuation), each
#     with its own workspace and embedding buffers;
#   - no global RNG use;
#   - every restart recorded; capped finite endpoints stay eligible;
#   - selection by the caller's rule, ties to the lower index: lowest final loss for
#     fit_motif, exact L1 for fit_entry_l1, rounded off-band loss for fit_epg;
#   - invalid inputs throw before solving; programming errors propagate;
#   - recognized numerical failures, recorded as invalid restarts:
#       nonfinite cost or ambient gradient at the start (checked before Manopt),
#       nonfinite cost or gradient during the solve (the dedicated
#       `NonfiniteObjective` exception from our callbacks, the only one caught),
#       and endpoints failing the finiteness, orthogonality, or determinant checks.

# The penalty types are defined in motif.jl, before the kernels. Nonsmoothness of the
# combined objective: the complex family's absolute term is active only when both its
# coefficient lambda and its weight w are positive.
__nonsmooth(::RealSchurPenalty, lambda) = false
__nonsmooth(penalty::ComplexSchurPenalty, lambda) = lambda > 0 && penalty.first_superdiag_weight > 0

"""
    NonfiniteObjective(kind, basis)

Raised by the solver callbacks when the cost (`kind = :nonfinite_cost`) or the
ambient gradient (`kind = :nonfinite_gradient`) is not representable at `basis`.
The restart driver catches only this exception type and records the restart as a
named numerical failure; every other exception propagates.
"""
struct NonfiniteObjective{TM <: AbstractMatrix} <: Exception
    kind::Symbol
    basis::TM
end

# The single whitelist of named numerical failures recorded as invalid restarts
# (at the start, before Manopt, or during the solve). Shared by every objective.
const NUMERICAL_FAILURE_STOPS = (:nonfinite_initial_cost, :nonfinite_initial_gradient,
    :nonfinite_cost, :nonfinite_gradient)

"""
    MotifObjective(A, mask, lambda, schur_penalty = RealSchurPenalty())

Validated SchurMO motif objective: square finite `A`, a finite nonnegative `mask` of
the same size, and `0 <= lambda <= 1`. `schur_penalty` is `RealSchurPenalty()` (the
default, unchanged) or `ComplexSchurPenalty(first_superdiag_weight = w)` with a weight
`w` chosen by the caller; there is no default weight.
"""
struct MotifObjective{TA <: AbstractMatrix, TM <: AbstractMatrix, TL <: Real, P}
    A::TA
    mask::TM
    lambda::TL
    schur_penalty::P
    function MotifObjective(A::TA, mask::TM, lambda, schur_penalty::P = RealSchurPenalty()) where {
            TA <: AbstractMatrix, TM <: AbstractMatrix, P}
        # The formulas are real; complex data is rejected rather than reinterpreted.
        eltype(A) <: Real || throw(ArgumentError(
            "A must have real entries, got element type $(eltype(A))"))
        eltype(mask) <: Real || throw(ArgumentError(
            "mask must have real entries, got element type $(eltype(mask))"))
        lambda isa Real || throw(ArgumentError(
            "lambda must be a real number, got $(typeof(lambda))"))
        schur_penalty isa Union{RealSchurPenalty, ComplexSchurPenalty} || throw(ArgumentError(
            "schur_penalty $(repr(schur_penalty)) is not implemented; use RealSchurPenalty() " *
            "or ComplexSchurPenalty(first_superdiag_weight = w)"))
        size(A, 1) == size(A, 2) || throw(ArgumentError(
            "A must be square, got size $(size(A))"))
        size(mask) == size(A) || throw(ArgumentError(
            "mask must have the size of A $(size(A)), got $(size(mask))"))
        all(isfinite, A) || throw(ArgumentError("A must have only finite entries"))
        all(isfinite, mask) || throw(ArgumentError("mask must have only finite entries"))
        all(>=(0), mask) || throw(ArgumentError("mask entries must be nonnegative"))
        0 <= lambda <= 1 || throw(ArgumentError(
            "lambda must satisfy 0 <= lambda <= 1, got $lambda"))
        return new{TA, TM, typeof(lambda), P}(A, mask, lambda, schur_penalty)
    end
end

"""
    SolverOptions(; kwargs...)

Explicit Riemannian conjugate gradient settings; library defaults are never relied on.

Paper settings (Table D1, chain experiments): `gradient_tol = 1e-8` and a step-size
threshold of `1e-10`; `max_iterations = 50_000` for the scaling and noise experiments
and `10_000` for the eigenvalue-complexity and L1-weight experiments. The default
`max_iterations = 10_000` matches only the latter. The paper names PyManopt 2.2.1
(Appendix D). Choices of this implementation, recorded with every run:

  - `coefficient`: Hestenes-Stiefel, assumed to match PyManopt's documented default
    rule; the paper does not state its rule.
  - `stepsize`: Manopt's Armijo line search. PyManopt's adaptive line search has no
    exact Manopt equivalent, so trajectories under this default may differ from
    PyManopt's; `PyManoptAdaptiveLinesearch()` below is a port of it.
  - `retraction_method = QRRetraction()`, the PyManopt default.
  - `vector_transport_method = ProjectionTransport()`, shared by CG and the coefficient.
  - `gradient_conversion = :pymanopt`: the ambient gradient `G` at `Q` becomes the
    Riemannian gradient `skew(Q' G) = (Q' G - G' Q) / 2`, PyManopt 2.2.1's
    `SpecialOrthogonalGroup` formula, in the driver. `:manifolds` passes `G` through
    Manopt's `EmbeddedManifoldObjective`, whose Manifolds.jl projection forms
    `skew(Q \\ G)` with an LU solve; equal for orthogonal `Q`, apart in floating point by
    roundoff of size about `eps * norm(G)` (large relative to a small Riemannian gradient
    near convergence), and the only conversion of this package before 2026-12-30.
  - `min_stepsize = 1e-10`: PyManopt's default, and the step-size threshold of the
    paper's Tables D1 and D2.
    It bounds the stepsize's reported last step: the multiplier of the search direction
    for Manopt's Armijo search, `alpha * norm(d)` (PyManopt's quantity) for the PyManopt
    ports.
  - `max_time = Inf`: no time cap. PyManopt's 1000 s cap and its 5000 cost-evaluation
    cap are unknown paper settings, not assumed.
  - `orthogonality_tol = 1e-10`: validation bound on `norm(Q' * Q - I)` for starts and
    endpoints.

PyManopt 2.2.1, the optimizer the paper names (Appendix D), with
`r = QRRetraction()` and `t = LieIdentityTransport()`:

  - `ConjugateGradient` (its defaults): `stepsize = PyManoptAdaptiveLinesearch(;
    retraction_method = r)`, `vector_transport_method = t` and `coefficient =
    Manopt.HestenesStiefelCoefficient(; vector_transport_method = t)`;
  - `SteepestDescent` (its defaults): `coefficient = Manopt.SteepestDescentCoefficient()`
    and `stepsize = PyManoptBacktrackingLinesearch(; retraction_method = r)`.

This profile needs `min_stepsize > 0`; `min_stepsize = 0` is unsupported. A rejected step
(reported step 0) leaves the gradient unchanged, so Manopt's Hestenes-Stiefel coefficient is
0/0 = NaN (PyManopt's evaluates to 0); a positive `min_stepsize` stops the run there, as
PyManopt does with its default 1e-10, while with 0 the next search fails.

The defaults above, except `gradient_conversion` (changed 2026-12-30), are those of
earlier versions of this package; `gradient_conversion = :manifolds` reproduces their
results. Known differences from PyManopt 2.2.1 under this profile, kept on purpose:

  - Caps: iterations count line searches, so `max_iterations = N` allows N, while
    PyManopt's `ConjugateGradient` counts the start as iteration 1 and its cap N allows
    N - 1. Caps stay as configured; on a
    cap-limited fit the extra search moved K1's band-500 motif score (n = 50, trial 1,
    restart 1) by about 2e-6.
  - Gradient stop of steepest descent (Appendix J): PyManopt's `SteepestDescent` tests
    the gradient norm of the point it stepped from, so it takes one more step after its
    test passes than this driver, which tests the new point; negligible at published
    scales.
  - Rejection: PyManopt keeps the iterate; Manopt still retracts with alpha = 0, which
    changes the basis at roundoff level, after which the run stops on `min_stepsize`.
  - Initial gradient test of conjugate gradient: PyManopt's `ConjugateGradient` tests
    the gradient norm of the start before its first line search and returns a start that
    already meets `gradient_tol`; Manopt tests it only after an iteration, so such a
    start, unless exactly stationary, takes a step first. PyManopt's `SteepestDescent`,
    like Manopt, steps first.

Pass factories (the default constructors) for `coefficient` and `stepsize`, so each
restart gets fresh line-search and direction state.

`gradient_tol` is absolute: it bounds the Frobenius norm of the Riemannian gradient,
which scales like `norm(A)^2` for the quadratic motif terms and like `norm(A)` for the
entrywise L1 objective of `fit_entry_l1` (a chosen subgradient there). A
`:gradient_tol` stop is therefore scale dependent and is not an accuracy certificate
for the endpoint. With `gradient_tol = 0` it fires only at an exactly zero
gradient; a start that has one is returned unchanged, with 0 iterations.
"""
struct SolverOptions{C, S, R, V}
    max_iterations::Int
    gradient_tol::Float64
    min_stepsize::Float64
    max_time::Float64
    orthogonality_tol::Float64
    coefficient::C
    stepsize::S
    retraction_method::R
    vector_transport_method::V
    gradient_conversion::Symbol
    function SolverOptions(max_iterations, gradient_tol, min_stepsize, max_time,
            orthogonality_tol, coefficient::C, stepsize::S, retraction_method::R,
            vector_transport_method::V, gradient_conversion) where {C, S, R, V}
        max_iterations >= 1 || throw(ArgumentError(
            "max_iterations must be at least 1, got $max_iterations"))
        gradient_tol >= 0 || throw(ArgumentError(
            "gradient_tol must be nonnegative, got $gradient_tol"))
        min_stepsize >= 0 || throw(ArgumentError(
            "min_stepsize must be nonnegative, got $min_stepsize"))
        max_time > 0 || throw(ArgumentError("max_time must be positive (seconds), got $max_time"))
        orthogonality_tol > 0 || throw(ArgumentError(
            "orthogonality_tol must be positive, got $orthogonality_tol"))
        gradient_conversion in (:pymanopt, :manifolds) || throw(ArgumentError(
            "gradient_conversion must be :pymanopt or :manifolds, got $(repr(gradient_conversion))"))
        return new{C, S, R, V}(max_iterations, gradient_tol, min_stepsize, max_time,
            orthogonality_tol, coefficient, stepsize, retraction_method,
            vector_transport_method, gradient_conversion)
    end
end

# The positional form before gradient_conversion existed (2026-12-30) gets its default.
SolverOptions(max_iterations, gradient_tol, min_stepsize, max_time, orthogonality_tol, coefficient,
    stepsize, retraction_method, vector_transport_method) =
    SolverOptions(max_iterations, gradient_tol, min_stepsize, max_time, orthogonality_tol, coefficient,
        stepsize, retraction_method, vector_transport_method, :pymanopt)

function SolverOptions(; max_iterations = 10_000, gradient_tol = 1e-8, min_stepsize = 1e-10,
        max_time = Inf, orthogonality_tol = 1e-10,
        retraction_method = Manifolds.QRRetraction(),
        vector_transport_method = Manifolds.ProjectionTransport(),
        coefficient = Manopt.HestenesStiefelCoefficient(;
            vector_transport_method = vector_transport_method),
        stepsize = Manopt.ArmijoLinesearch(; retraction_method = retraction_method),
        gradient_conversion = :pymanopt)
    return SolverOptions(max_iterations, gradient_tol, min_stepsize, max_time,
        orthogonality_tol, coefficient, stepsize, retraction_method, vector_transport_method,
        gradient_conversion)
end

# PyManopt 2.2.1 line searches and vector transport, ported from
# pymanopt/optimizers/line_search.py and pymanopt/manifolds/group.py
# (BSD 3-Clause; notice in THIRD_PARTY_NOTICES.md). A search
# starts from PyManopt's f0 (the cost at the iterate), df0 = <grad f, d> and norm(d). As in
# PyManopt, a final trial is rejected (alpha = 0) only if its cost is strictly higher than
# f0, so a trial of equal cost is kept; after a rejection Manopt still retracts with
# alpha = 0, which keeps the iterate up to roundoff. The reported last step size, which
# StopWhenStepsizeLess compares with `min_stepsize`, is alpha * norm(d), the quantity
# PyManopt compares with its min_step_size. The memory lives in
# the stepsize object: the factories build a new one for every solve and initialize_stepsize!
# resets it when the solver starts, as PyManopt copies a fresh line searcher per `run`, so
# nothing carries over between restarts, threads or epsilon stages. A constructed step size
# (not a factory) keeps that memory and its trial buffer, so it must not be shared between
# solves that run concurrently.

"""
    PyManoptAdaptiveLinesearch(; retraction_method)

Factory for a port of PyManopt 2.2.1's `AdaptiveLineSearcher` with its defaults
(contraction 0.5, sufficient decrease 0.5, at most 10 backtracks), the default line search
of PyManopt's `ConjugateGradient`. The first trial of a solve is `alpha = 1 / norm(d)`; later
searches start at the remembered alpha, kept after exactly one backtrack and doubled
otherwise. The reported step size is `alpha * norm(d)`. `retraction_method` defaults to
`QRRetraction()`, PyManopt's and `SolverOptions`'; it must be the solver's retraction, since
the search evaluates the trials the solver then steps to.
"""
PyManoptAdaptiveLinesearch(args...; kwargs...) =
    Manopt.ManifoldDefaultsFactory(PyManoptAdaptiveLinesearchStepsize, args...; kwargs...)

"""
    PyManoptBacktrackingLinesearch(; retraction_method)

Factory for a port of PyManopt 2.2.1's `BackTrackingLineSearcher` with its defaults
(contraction 0.5, sufficient decrease 1e-4, optimism 2, at most 25 backtracks), the
default line search of PyManopt's `SteepestDescent`. The first trial of a solve is
`alpha = 1 / norm(d)`; later trials are `2 * (f0 - f0_previous) / df0 * 2` (optimism 2),
where `f0_previous` is the start cost of the previous search, rejected ones included. The
reported step size is `alpha * norm(d)`. `retraction_method` as for
`PyManoptAdaptiveLinesearch`.
"""
PyManoptBacktrackingLinesearch(args...; kwargs...) =
    Manopt.ManifoldDefaultsFactory(PyManoptBacktrackingLinesearchStepsize, args...; kwargs...)

mutable struct PyManoptAdaptiveLinesearchStepsize{R <: ManifoldsBase.AbstractRetractionMethod} <: Manopt.Linesearch
    retraction_method::R
    oldalpha::Float64        # PyManopt's _oldalpha; NaN (None) until the first search
    last_stepsize::Float64   # alpha * norm(d) of the last search; Inf before the first
    trial::Matrix{Float64}   # owned trial point, sized at the first search
end
PyManoptAdaptiveLinesearchStepsize(M::ManifoldsBase.AbstractManifold;
    retraction_method = ManifoldsBase.QRRetraction()) =
    PyManoptAdaptiveLinesearchStepsize(retraction_method, NaN, Inf, Matrix{Float64}(undef, 0, 0))

mutable struct PyManoptBacktrackingLinesearchStepsize{R <: ManifoldsBase.AbstractRetractionMethod} <: Manopt.Linesearch
    retraction_method::R
    oldf0::Float64           # PyManopt's _oldf0; NaN (None) until the first search
    last_stepsize::Float64   # alpha * norm(d) of the last search; Inf before the first
    trial::Matrix{Float64}   # owned trial point, sized at the first search
end
PyManoptBacktrackingLinesearchStepsize(M::ManifoldsBase.AbstractManifold;
    retraction_method = ManifoldsBase.QRRetraction()) =
    PyManoptBacktrackingLinesearchStepsize(retraction_method, NaN, Inf, Matrix{Float64}(undef, 0, 0))

function (ls::PyManoptAdaptiveLinesearchStepsize)(mp::Manopt.AbstractManoptProblem,
        s::Manopt.AbstractManoptSolverState, k::Int, d; gradient = nothing, kwargs...)
    alpha, evaluations, _, norm_d = __pymanopt_search(mp, s, d, gradient, ls, 0.5, 0.5, 10) do f0, df0, norm_d
        isnan(ls.oldalpha) ? 1 / norm_d : ls.oldalpha
    end
    # PyManopt: keep pace after exactly one backtrack, otherwise speed up. With a zero
    # direction there was no search (PyManopt's CG stops on its initial gradient test first).
    evaluations == 0 || (ls.oldalpha = evaluations == 2 ? alpha : 2 * alpha)
    ls.last_stepsize = alpha * norm_d
    return alpha
end

function (ls::PyManoptBacktrackingLinesearchStepsize)(mp::Manopt.AbstractManoptProblem,
        s::Manopt.AbstractManoptSolverState, k::Int, d; gradient = nothing, kwargs...)
    alpha, _, f0, norm_d = __pymanopt_search(mp, s, d, gradient, ls, 0.5, 1e-4, 25) do f0, df0, norm_d
        isnan(ls.oldf0) ? 1 / norm_d : 2 * (f0 - ls.oldf0) / df0 * 2
    end
    ls.oldf0 = f0   # PyManopt sets _oldf0 at the end of every search, rejected ones included
    ls.last_stepsize = alpha * norm_d
    return alpha
end

Manopt.get_last_stepsize(ls::Union{PyManoptAdaptiveLinesearchStepsize, PyManoptBacktrackingLinesearchStepsize},
    ::Any...) = ls.last_stepsize
function Manopt.initialize_stepsize!(ls::PyManoptAdaptiveLinesearchStepsize)
    ls.oldalpha, ls.last_stepsize = NaN, Inf
    return ls
end
function Manopt.initialize_stepsize!(ls::PyManoptBacktrackingLinesearchStepsize)
    ls.oldf0, ls.last_stepsize = NaN, Inf
    return ls
end

# One PyManopt search along d from the iterate of state s: the first trial
# initial_alpha(f0, df0, norm_d), then contraction while the sufficient-decrease (Armijo)
# condition fails, at most max_backtracks times; a final trial whose cost is strictly higher
# than f0 is rejected (alpha = 0). Trials are evaluated at retract(p, alpha * d) exactly as the
# solver then steps. Returns alpha, the number of trial cost evaluations, f0 and norm(d).
# A zero direction (an exactly stationary iterate: Manopt's gradient test skips the start,
# PyManopt's does not) gives alpha = 0 without trials, so the reported step is 0 and the run
# stops at that iterate (on its gradient test, or on min_stepsize) instead of evaluating the
# cost at 1 / norm(d) = Inf.
function __pymanopt_search(initial_alpha, mp, s, d, gradient, ls, contraction,
        sufficient_decrease, max_backtracks)
    M, p = Manopt.get_manifold(mp), Manopt.get_iterate(s)
    # Float64 matrices use the owned trial buffer (assigned once: the closure below
    # captures it); other points get allocated trials.
    buffer = !(p isa Matrix{Float64}) ? nothing :
        size(ls.trial) == size(p) ? ls.trial : (ls.trial = similar(p))
    X = gradient === nothing ? Manopt.get_gradient(mp, p) : gradient
    f0 = Manopt.get_cost(mp, p)
    df0 = ManifoldsBase.inner(M, p, X, d)
    norm_d = ManifoldsBase.norm(M, p, d)
    iszero(norm_d) && return 0.0, 0, f0, norm_d
    # Each trial point is written into the buffer (or a new array); the cost keeps no reference.
    m = ls.retraction_method
    trial(a) = Manopt.get_cost(mp, buffer === nothing ? ManifoldsBase.retract_fused(M, p, d, a, m) :
        ManifoldsBase.retract_fused!(M, buffer, p, d, a, m))
    alpha = Float64(initial_alpha(f0, df0, norm_d))
    newf, evaluations = trial(alpha), 1
    while newf > f0 + sufficient_decrease * alpha * df0 && evaluations <= max_backtracks
        alpha *= contraction
        newf, evaluations = trial(alpha), evaluations + 1
    end
    newf > f0 && (alpha = 0.0)
    return alpha, evaluations, f0, norm_d
end

"""
    LieIdentityTransport()

Vector transport on `Manifolds.Rotations` and `Manifolds.OrthogonalMatrices` that returns
the stored tangent representation unchanged. Both store the tangent vector `p * X` at `p` as
its skew-symmetric factor `X` (Frobenius metric), as PyManopt 2.2.1's
`SpecialOrthogonalGroup` does, whose `transport` returns that factor unchanged.
"""
struct LieIdentityTransport <: ManifoldsBase.AbstractVectorTransportMethod end
ManifoldsBase.vector_transport_to!(::Union{Manifolds.Rotations, Manifolds.OrthogonalMatrices}, Y, p, X, q,
    ::LieIdentityTransport) = copyto!(Y, X)

# The QR retraction of Manifolds.jl on Rotations and OrthogonalMatrices, with owned buffers.
# Manifolds' retract_qr_fused! forms A = p + p * (t * X), factors A = QR with LAPACK geqrt
# (block size min(n, 36), as qr does), and returns Q * Diagonal(sign.(diag(R) .+ 0.5)); it
# allocates about five n x n arrays per call and forms Q twice (copyto!, then mul!). This
# makes the same BLAS and LAPACK calls on the same operands in the same order, so its
# result is identical to the last bit, without those allocations or the first formation.
# It also keeps its last inputs and result: Manopt's CG step retracts to the point that the
# line search's accepted trial just computed (the same p, X and t), which PyManopt does not
# repeat; that call copies the stored result. Inputs match under isequal (signed zeros
# differ; NaN matches NaN whatever its payload, and a NaN input fails the solve anyway, as
# NonfiniteObjective). Only Float64 matrices of the instance's size and a
# Float64 t take this path; anything else goes to Manifolds' QRRetraction unchanged. The
# results are identical for the same sequence of iterations; under a time cap the faster
# code can complete more iterations. One instance serves one restart (__run_restart
# creates it); it is not safe to share across concurrent solves.
mutable struct BufferedQRRetraction <: ManifoldsBase.AbstractRetractionMethod
    tX::Matrix{Float64}     # t * X
    A::Matrix{Float64}      # p + p * (t * X), then the geqrt factors
    T::Matrix{Float64}      # geqrt block reflector factor
    p::Matrix{Float64}      # inputs and result of the last completed call
    X::Matrix{Float64}
    q::Matrix{Float64}
    t::Float64
    valid::Bool             # p, X, t and q describe a completed call
    reused::Int             # calls answered from the stored result
end
function BufferedQRRetraction(n::Integer)
    z() = zeros(n, n)
    return BufferedQRRetraction(z(), z(), zeros(min(n, 36), n), z(), z(), z(), NaN, false, 0)
end

const __QRGroup = Union{Manifolds.Rotations, Manifolds.OrthogonalMatrices}
ManifoldsBase.retract_fused!(M::__QRGroup, q, p, X, t::Number, ::BufferedQRRetraction) =
    ManifoldsBase.retract_fused!(M, q, p, X, t, ManifoldsBase.QRRetraction())
ManifoldsBase.retract!(M::__QRGroup, q, p, X, r::BufferedQRRetraction) =
    ManifoldsBase.retract_fused!(M, q, p, X, one(eltype(X)), r)

function ManifoldsBase.retract_fused!(M::__QRGroup, q::Matrix{Float64}, p::Matrix{Float64},
        X::Matrix{Float64}, t::Float64, r::BufferedQRRetraction)
    size(p) == size(X) == size(q) == size(r.p) ||
        return ManifoldsBase.retract_fused!(M, q, p, X, t, ManifoldsBase.QRRetraction())
    if r.valid && isequal(t, r.t) && isequal(p, r.p) && isequal(X, r.X)
        r.reused += 1
        return copyto!(q, r.q)
    end
    r.valid = false          # until this call completes
    copyto!(r.p, p)          # before q is written: q may alias p
    copyto!(r.X, X)
    r.t = t
    r.tX .= t .* X
    mul!(r.A, p, r.tX)
    r.A .= p .+ r.A
    LinearAlgebra.LAPACK.geqrt!(r.A, r.T)
    fill!(q, 0)
    for i in axes(q, 1)
        q[i, i] = sign(r.A[i, i] + 0.5)
    end
    LinearAlgebra.LAPACK.gemqrt!('L', 'N', r.A, r.T, q)
    copyto!(r.q, q)
    r.valid = true
    return q
end

# The step size of `options` with the restart's buffered retraction `r` wherever it would
# retract with a plain QR retraction: a factory of Manopt's Armijo search whose retraction
# keyword is a QRRetraction, or of a PyManopt line search with that keyword or without it
# (QR is its default). Anything else, other factories included, is returned unchanged.
function __with_retraction(f::Manopt.ManifoldDefaultsFactory{S}, r) where {S}
    k = NamedTuple(f.kwargs)
    pymanopt = S <: Union{PyManoptAdaptiveLinesearchStepsize, PyManoptBacktrackingLinesearchStepsize}
    (pymanopt || S <: Manopt.ArmijoLinesearchStepsize) || return f
    plain_qr = haskey(k, :retraction_method) ? k.retraction_method isa ManifoldsBase.QRRetraction : pymanopt
    (plain_qr && f.M === nothing) || return f
    return Manopt.ManifoldDefaultsFactory(S, f.args...; requires_manifold = f.constructor_requires_manifold,
        requires_point = f.constructor_requires_point, merge(k, (; retraction_method = r))...)
end
__with_retraction(stepsize, r) = stepsize

"""
    RestartRecord

One restart's complete outcome:

  - `index`, `start` (a copy), and the final basis `Q`; for a numerical failure
    during the solve, `Q` is the basis at which evaluation failed;
  - `T = Q' * A * Q` and `losses`, the objective's components with `total`
    (`schur`, `motif`, `total` for `fit_motif`; `band`, `negative`, `sparsity`,
    `total` for `fit_epg`);
  - the Riemannian `gradient_norm` (`NaN` when it cannot be evaluated); for a
    nonsmooth objective, the norm of the projected chosen subgradient,
    `orthogonality_error = norm(Q' * Q - I)`, and `determinant`;
  - `stop`: either the symbols of the active stopping criteria (`:gradient_tol`,
    `:iteration_cap`, `:min_stepsize`, `:time_cap`), or one named numerical
    failure: `:nonfinite_initial_cost` or `:nonfinite_initial_gradient` (detected at
    the start, before the solver runs), or `:nonfinite_cost` or
    `:nonfinite_gradient` (during the solve);
  - `iterations` (`0` when the solver did not run, `nothing` when a numerical
    failure interrupted it), `cost_evaluations`, `gradient_evaluations`, and
    `elapsed_seconds`;
  - `valid`: every quantity is finite and `Q` passes the orthogonality and
    determinant checks. Only valid restarts are eligible for selection.
"""
struct RestartRecord{TM <: AbstractMatrix, TL <: NamedTuple, TF <: Real}
    index::Int
    start::TM
    Q::TM
    T::TM
    losses::TL
    gradient_norm::TF
    orthogonality_error::TF
    determinant::TF
    stop::Vector{Symbol}
    iterations::Union{Int, Nothing}
    cost_evaluations::Int
    gradient_evaluations::Int
    elapsed_seconds::Float64
    valid::Bool
end

"""
    MotifFit

Result of `fit_motif`: `status` (`:ok` or `:all_failed`), the `selected` restart
index (or `nothing`), every `restarts` record, the `objective`, the `solver` options,
and `nonsmooth`, which records whether the objective has a nonsmooth term.
Use `selected_restart(fit)` for the chosen record.
"""
struct MotifFit{R <: RestartRecord, O <: MotifObjective, S <: SolverOptions}
    status::Symbol
    selected::Union{Int, Nothing}
    restarts::Vector{R}
    objective::O
    solver::S
    nonsmooth::Bool
end

"""
    selected_restart(fit)

The selected `RestartRecord`, or `nothing` when every restart failed.
"""
selected_restart(fit::MotifFit) = fit.selected === nothing ? nothing : fit.restarts[fit.selected]

"""
    select_lowest_final_loss(records)

Index of the valid record with the lowest final combined loss (`r.losses.total`),
with ties going to the lower index; `nothing` if no record is valid. Never uses a
generating basis or ground truth.
"""
function select_lowest_final_loss(records)
    best = nothing
    best_total = nothing
    for (k, record) in enumerate(records)
        record.valid || continue
        if best === nothing || record.losses.total < best_total
            best = k
            best_total = record.losses.total
        end
    end
    return best
end

"""
    fit_motif(A, mask; lambda, starts, solver = SolverOptions(),
              schur_penalty = RealSchurPenalty())

Fit SchurMO's combined Schur and motif loss over `SO(n)` from each explicit start in
`starts` (an ordered collection of `n`-by-`n` rotation matrices), using Riemannian
conjugate gradient (Manopt.jl). Returns a `MotifFit` with every restart recorded and
the restart of lowest final combined loss selected.

Starts are validated (size, finiteness, orthogonality, determinant +1) and copied
before any solve; invalid input throws `ArgumentError`. No global random state is
used. Generate starts in the caller, for example with
`rand(rng, Manifolds.Rotations(n))` and an explicit `rng`.

`A` and `mask` are copied once and the restarts share that copy, so the stored
`objective` does not change when the caller later overwrites either array.

`schur_penalty` defaults to `RealSchurPenalty()`, unchanged. It may instead be
`ComplexSchurPenalty(first_superdiag_weight = w)` with a weight `w` chosen by the caller
(no default). With `lambda > 0` and `w > 0` that objective has a nonsmooth absolute-value term, the solver
follows the chosen subgradient with `sign(0) = 0`, and `nonsmooth` is set;
`motif_endpoint_status(fit)` reports each restart's stop label and what its
`gradient_norm` measures.
"""
function fit_motif(A, mask; lambda, starts, solver::SolverOptions = SolverOptions(),
        schur_penalty = RealSchurPenalty())
    objective = MotifObjective(copy(A), copy(mask), lambda, schur_penalty)   # owned snapshot
    records = __fit_restarts(objective, starts, solver)
    selected = select_lowest_final_loss(records)
    status = selected === nothing ? :all_failed : :ok
    return MotifFit(status, selected, records, objective, solver, __nonsmooth(objective))
end

# The shared restart loop: validated, copied starts; one solve per start. The
# feasible set is SO(n) (`Rotations`, the default, used by fit_motif and fit_epg)
# or, for a caller that needs both determinant components (fit_entry_l1), O(n)
# (`OrthogonalMatrices`). A run never changes component, so on O(n) each endpoint
# must keep its start's determinant sign (__restart_record).
function __fit_restarts(objective, starts, solver::SolverOptions; manifold = nothing)
    n = size(objective.A, 1)
    manifold = something(manifold, Manifolds.Rotations(n))
    manifold in (Manifolds.Rotations(n), Manifolds.OrthogonalMatrices(n)) || throw(ArgumentError(
        "manifold must be Rotations($n) or OrthogonalMatrices($n), got $manifold"))
    owned_starts = __validated_starts(starts, n, solver.orthogonality_tol;
        special = manifold == Manifolds.Rotations(n))
    return [__run_restart(objective, manifold, k, start, solver)
            for (k, start) in enumerate(owned_starts)]
end

# Motif objective methods of the private driver interface.
__nonsmooth(objective::MotifObjective) = __nonsmooth(objective.schur_penalty, objective.lambda)
__workspace(::MotifObjective, Q) = MotifWorkspace(Q)
__cost!(workspace, o::MotifObjective, Q) = __motif_cost!(workspace, o.A, o.mask, o.lambda, Q, o.schur_penalty)
__egrad!(G, workspace, o::MotifObjective, Q) =
    __motif_egrad!(G, workspace, o.A, o.mask, o.lambda, Q, o.schur_penalty)
__endpoint_losses(o::MotifObjective, T, Q) = __motif_losses(T, o.mask, o.lambda, o.schur_penalty)
__egrad(o::MotifObjective, Q) = motif_egrad(o.A, o.mask, o.lambda, Q; schur_penalty = o.schur_penalty)

# Stop label shared by the EPG endpoints and motif_endpoint_status, independent of the
# valid flag: a named numerical failure, else uncertified when the objective is
# nonsmooth, else a smooth stop. None of the three is a minimality certificate.
__certification(record, nonsmooth) = any(in(NUMERICAL_FAILURE_STOPS), record.stop) ? :numerical_failure :
    nonsmooth ? :stopped_uncertified : :smooth_stop

"""
    motif_endpoint_status(fit)

Computed per-restart diagnostics of a `fit_motif` result (no stored layout changes): the
penalty kind and weight (`nothing` for the real penalty), `lambda`, whether the absolute
first-superdiagonal term is active (`lambda > 0` and `w > 0`), the subgradient convention,
validity, a copy of the raw stops, the stop label (`:numerical_failure`,
`:stopped_uncertified` or `:smooth_stop`, independent of validity; none certifies a
minimum) and what the record's `gradient_norm` measures.
"""
function motif_endpoint_status(fit::MotifFit)
    penalty, lambda = fit.objective.schur_penalty, fit.objective.lambda
    complex = penalty isa ComplexSchurPenalty
    active = __nonsmooth(penalty, lambda)
    return [(; restart = r.index, penalty = complex ? :complex_schur : :real_schur,
        first_superdiag_weight = complex ? penalty.first_superdiag_weight : nothing, lambda,
        absolute_term_active = active, subgradient_convention = complex ? :sign_zero_is_zero : :none,
        valid = r.valid, stop = copy(r.stop), certification = __certification(r, fit.nonsmooth),
        gradient_norm_kind = active ? :projected_chosen_subgradient : :riemannian_gradient) for r in fit.restarts]
end

# `special = true` (SO(n)) also requires a positive determinant; on O(n) either
# nonzero sign is a valid component, and the orthogonality check controls the
# magnitude.
function __validated_starts(starts, n, orthogonality_tol; special = true)
    # Copy each start as it is yielded, in one pass: a generator may refill one buffer.
    owned = [copy(start) for start in starts]
    isempty(owned) && throw(ArgumentError("starts must contain at least one basis"))
    for (k, start) in enumerate(owned)
        size(start) == (n, n) || throw(ArgumentError(
            "start $k must be $n x $n, got $(size(start))"))
        eltype(start) == Float64 || throw(ArgumentError(
            "start $k has element type $(eltype(start)); fits require real Float64 " *
            "bases (convert with Float64.(start); Float32 is unsupported because the " *
            "Manifolds QR retraction fails for Float32 points with Manopt's Float64 step)"))
        all(isfinite, start) || throw(ArgumentError("start $k has nonfinite entries"))
        error = norm(start' * start - I)
        error <= orthogonality_tol || throw(ArgumentError(
            "start $k is not orthogonal: norm(Q'Q - I) = $error > $orthogonality_tol"))
        if special
            det(start) > 0 || throw(ArgumentError(
                "start $k has determinant $(det(start)); SO(n) requires +1"))
        else
            # A component needs a nonzero determinant sign; a loose orthogonality
            # tolerance alone would admit a singular start.
            det(start) != 0 || throw(ArgumentError(
                "start $k is singular (determinant 0); O(n) needs a determinant sign"))
        end
    end
    return owned
end

# Embedding wrapper with owned buffers. The public positional constructor stores the
# given point and tangent buffers and draws no random point, unlike the
# `objective_type = :Euclidean` shorthand in Manopt's CG, which calls `rand(M)`.
function __embedded_objective(objective, workspace, start)
    gradient_objective = Manopt.ManifoldGradientObjective(ObjectiveCost(objective, workspace),
        ObjectiveGradient(objective, workspace); evaluation = Manopt.InplaceEvaluation())
    return Manopt.EmbeddedManifoldObjective(gradient_objective, copy(start),
        fill!(similar(start), 0))
end

function __embedded_objective(objective, start)
    return __embedded_objective(objective, __workspace(objective, start), start)
end

# The Riemannian objective with PyManopt 2.2.1's conversion (SpecialOrthogonalGroup's
# euclidean_to_riemannian_gradient, multiskew(point' G)): the gradient callback writes
# skew(Q' G), the skew factor that Rotations and OrthogonalMatrices store as the tangent
# vector Q * X, so Manopt receives it without a further conversion.
function __skew_objective(objective, workspace, start)
    return Manopt.ManifoldGradientObjective(ObjectiveCost(objective, workspace),
        SkewObjectiveGradient(objective, workspace, similar(start), similar(start));
        evaluation = Manopt.InplaceEvaluation())
end

# The Riemannian gradient (its skew factor) of the ambient gradient G at Q under
# `conversion`; allocating, for the zero-gradient start check and the endpoint record.
function __riemannian_gradient(conversion, manifold, Q, G)
    conversion === :manifolds && return Manifolds.project(manifold, Q, G)
    S = Q' * G
    return (S .- S') ./ 2
end

# Callable structs for Manopt (no closures). Manopt calls them on the embedding.
struct ObjectiveCost{O, W}
    objective::O
    workspace::W
end

function (f::ObjectiveCost)(embedding, q)
    cost = __cost!(f.workspace, f.objective, q)
    isfinite(cost) || throw(NonfiniteObjective(:nonfinite_cost, copy(q)))
    return cost
end

struct ObjectiveGradient{O, W}
    objective::O
    workspace::W
end

function (g::ObjectiveGradient)(embedding, X, q)
    __egrad!(X, g.workspace, g.objective, q)
    all(isfinite, X) || throw(NonfiniteObjective(:nonfinite_gradient, copy(q)))
    return X
end

struct SkewObjectiveGradient{O, W, TM}
    objective::O
    workspace::W
    G::TM    # ambient gradient
    S::TM    # Q' * G
end

function (g::SkewObjectiveGradient)(M, X, q)
    __egrad!(g.G, g.workspace, g.objective, q)
    all(isfinite, g.G) || throw(NonfiniteObjective(:nonfinite_gradient, copy(q)))
    mul!(g.S, q', g.G)
    X .= (g.S .- g.S') ./ 2
    return X
end

# Representability at the start, checked with the allocating kernels before Manopt.
function __initial_failure(objective, start)
    T = start' * (objective.A * start)
    isfinite(__endpoint_losses(objective, T, start).total) ||
        return :nonfinite_initial_cost
    all(isfinite, __egrad(objective, start)) ||
        return :nonfinite_initial_gradient
    return nothing
end

function __stopping_criterion(options::SolverOptions)
    # Manopt's gradient test is strict, so a zero tolerance would miss an exactly zero
    # gradient, whose next conjugate gradient coefficient is 0/0. The smallest positive
    # threshold accepts only that case.
    criterion = Manopt.StopAfterIteration(options.max_iterations) |
                Manopt.StopWhenGradientNormLess(max(options.gradient_tol, nextfloat(0.0))) |
                Manopt.StopWhenStepsizeLess(options.min_stepsize)
    if isfinite(options.max_time)
        criterion = criterion |
                    Manopt.StopAfter(Dates.Millisecond(round(Int, 1000 * options.max_time)))
    end
    return criterion
end

__stop_symbol(::Manopt.StopAfterIteration) = :iteration_cap
__stop_symbol(::Manopt.StopWhenGradientNormLess) = :gradient_tol
__stop_symbol(::Manopt.StopWhenStepsizeLess) = :min_stepsize
__stop_symbol(::Manopt.StopAfter) = :time_cap
__stop_symbol(criterion) = Symbol(nameof(typeof(criterion)))

function __run_restart(objective, manifold, index, start, options)
    initial_failure = __initial_failure(objective, start)
    if initial_failure !== nothing
        return __restart_record(objective, manifold, index, start, copy(start),
            [initial_failure], 0, 0, 0, 0.0, options)
    end
    # Manopt tests the gradient only after a step, and even a zero step moves the basis by
    # roundoff, off an exactly zero gradient. Positive tolerances keep Manopt's behavior.
    if iszero(options.gradient_tol) && iszero(__riemannian_gradient(options.gradient_conversion,
            manifold, start, __egrad(objective, start)))
        return __restart_record(objective, manifold, index, start, copy(start),
            [:gradient_tol], 0, 0, 0, 0.0, options)
    end
    workspace = __workspace(objective, start)
    manopt_objective = options.gradient_conversion === :pymanopt ?
        __skew_objective(objective, workspace, start) :
        __embedded_objective(objective, workspace, start)
    iterate = copy(start)
    # The QR retraction with owned buffers, shared by the solver and its line search
    # (identical results, fewer allocations, no repeated retraction; see
    # BufferedQRRetraction). Other retractions are used as given.
    retraction, stepsize = options.retraction_method, options.stepsize
    if retraction isa ManifoldsBase.QRRetraction && start isa Matrix{Float64} &&
       manifold isa Union{Manifolds.Rotations, Manifolds.OrthogonalMatrices}
        retraction = BufferedQRRetraction(size(start, 1))
        stepsize = __with_retraction(stepsize, retraction)
    end
    started = time_ns()
    state = try
        Manopt.conjugate_gradient_descent!(manifold, manopt_objective, iterate;
            coefficient = options.coefficient,
            stepsize = stepsize,
            retraction_method = retraction,
            vector_transport_method = options.vector_transport_method,
            stopping_criterion = __stopping_criterion(options),
            return_state = true)
    catch failure
        failure isa NonfiniteObjective || rethrow()
        return __restart_record(objective, manifold, index, start, failure.basis,
            [failure.kind], nothing, workspace.cost_evaluations[],
            workspace.gradient_evaluations[], (time_ns() - started) / 1e9, options)
    end
    elapsed = (time_ns() - started) / 1e9
    solver_state = Manopt.get_state(state)
    Q = copy(Manopt.get_solver_result(solver_state))
    criteria = Manopt.get_active_stopping_criteria(Manopt.get_stopping_criterion(solver_state))
    stop = Symbol[__stop_symbol(c) for c in criteria]
    return __restart_record(objective, manifold, index, start, Q, stop,
        Manopt.get_count(solver_state, :Iterations), workspace.cost_evaluations[],
        workspace.gradient_evaluations[], elapsed, options)
end

# Endpoint diagnostics recomputed from Q with allocating kernels, independent of
# the solver's workspace state.
function __restart_record(objective, manifold, index, start, Q, stop, iterations,
        cost_evaluations, gradient_evaluations, elapsed, options)
    orthogonality_tol = options.orthogonality_tol
    T = Q' * (objective.A * Q)
    losses = __endpoint_losses(objective, T, Q)
    nan = convert(eltype(Q), NaN)
    finite_Q = all(isfinite, Q)
    orthogonality_error = finite_Q ? norm(Q' * Q - I) : nan
    determinant = finite_Q ? det(Q) : nan
    # The endpoint must lie in its start's determinant component. Starts on SO(n)
    # are validated with det > 0, so there this is exactly `determinant > 0`.
    geometry_ok = finite_Q && orthogonality_error <= orthogonality_tol &&
                  determinant * sign(det(start)) > 0
    # Convert to the Riemannian gradient only for a valid basis and a finite ambient
    # gradient; otherwise record NaN rather than pass nonfinite data to LAPACK.
    gradient_norm = nan
    if geometry_ok
        egrad = __egrad(objective, Q)
        if all(isfinite, egrad)
            gradient_norm = norm(__riemannian_gradient(options.gradient_conversion, manifold, Q, egrad))
        end
    end
    failed = any(in(NUMERICAL_FAILURE_STOPS), stop)
    valid = !failed && geometry_ok && all(isfinite, T) && all(isfinite, values(losses)) &&
            isfinite(gradient_norm)
    return RestartRecord(index, start, Q, T, losses, gradient_norm, orthogonality_error,
        determinant, stop, iterations, cost_evaluations, gradient_evaluations, elapsed, valid)
end
