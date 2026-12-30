# Masks, losses, ambient gradients, and the motif score (lower convention).
# Paper (arXiv:2612.02840v1): Sec. 3.2 (objective), Sec. 4 and Appendix D.1 (motif
# score), Appendix B.1 (band mask).

"""
    band_mask(n, beta)

Binary `n`-by-`n` mask penalizing entries below the `beta`-th subdiagonal:
`M[i, j] = 1` if `i > j + beta`, otherwise `0` (paper Appendix B.1). The range
`1 <= beta <= n - 1` of that definition is enforced.
"""
function band_mask(n::Integer, beta::Integer)
    1 <= beta <= n - 1 || throw(ArgumentError(
        "bandwidth must satisfy 1 <= beta <= n - 1, got beta = $beta for n = $n"))
    return [i > j + beta ? 1.0 : 0.0 for i in 1:n, j in 1:n]
end

"""
    circular_band_mask(n, beta)

Binary `n`-by-`n` ring mask of the EPG experiment (paper Appendix F):
`M[i, j] = 1` if `min(abs(i - j), n - abs(i - j)) > beta`, otherwise `0`. Symmetric
and not triangular. Requires `0 <= beta < fld(n, 2)`, so that some entry is
penalized.
"""
function circular_band_mask(n::Integer, beta::Integer)
    0 <= beta < fld(n, 2) || throw(ArgumentError(
        "circular bandwidth must satisfy 0 <= beta < fld(n, 2), got beta = $beta for n = $n"))
    return [min(abs(i - j), n - abs(i - j)) > beta ? 1.0 : 0.0 for i in 1:n, j in 1:n]
end

"""
    chain_mask(n)

Chain motif mask `band_mask(n, 1)`: penalizes `T[i, j]` for `j < i - 1`.
"""
chain_mask(n::Integer) = band_mask(n, 1)

"""
    RealSchurPenalty()

The real-spectrum Schur penalty `sum over i < j of T[i, j]^2` (paper Sec. 3.2).
Smooth. The default penalty everywhere.
"""
struct RealSchurPenalty end

"""
    ComplexSchurPenalty(; first_superdiag_weight)

The complex-eigenvalue Schur penalty family described in paper Sec. 3.2, on real matrices:
`sum over j > i + 1 of T[i, j]^2 + w * sum over i of abs(T[i, i + 1])`, with the
required weight `w = first_superdiag_weight`, a finite nonnegative real number, not a
`Bool` (no default, and no natural scale: `w` multiplies an absolute value beside squared
terms). `w = 0` leaves the first superdiagonal unpenalized, a degenerate control and not
`RealSchurPenalty()`. With `lambda > 0` and `w > 0` the objective can be nonsmooth where a
first-superdiagonal entry is zero; gradients use the chosen ambient subgradient with
`sign(0) = 0`.
"""
struct ComplexSchurPenalty{T <: Real}
    first_superdiag_weight::T
    function ComplexSchurPenalty{T}(w::T) where {T <: Real}
        !(w isa Bool) && isfinite(w) && w >= 0 || throw(ArgumentError(
            "first_superdiag_weight must be a finite nonnegative real number (not a Bool), got $(repr(w))"))
        return new{T}(w)
    end
end
ComplexSchurPenalty(; first_superdiag_weight::Real) = ComplexSchurPenalty{typeof(first_superdiag_weight)}(first_superdiag_weight)

# Size check of the public loss and gradient functions: the kernels index the mask by
# the axes of T, so a larger mask would otherwise be read only in its upper-left part.
# A `UniformScaling` operand (`I`) has no size and takes that of the others.
function __check_evaluation_sizes(A, M, Q)
    n = nothing
    for (name, X) in (("A", A), ("mask", M), ("Q", Q))
        X isa LinearAlgebra.UniformScaling && continue
        n === nothing && (n = size(X, 1))
        size(X) == (n, n) || throw(ArgumentError(
            "A, the mask and Q must be square with one common size; expected $n x $n for $name, got size $(size(X))"))
    end
    return nothing
end

"""
    motif_losses(A, M, lambda, Q; schur_penalty = RealSchurPenalty())

Components of the SchurMO objective at the basis `Q`, where `T = Q' * A * Q`:

  - `schur`: the Schur penalty, by default `sum over i < j of T[i, j]^2` (strictly upper
    entries; paper Sec. 3.2), or the `ComplexSchurPenalty` family,
  - `motif = sum over i, j of (M[i, j] * T[i, j])^2` (mask weights are squared),
  - `total = lambda * schur + (1 - lambda) * motif`.

Returns a `NamedTuple`. The formula is evaluated as written for any square `Q`;
orthogonality is not checked here. `M` and `Q` must have the size of `A`.
"""
function motif_losses(A, M, lambda, Q; schur_penalty = RealSchurPenalty())
    __check_evaluation_sizes(A, M, Q)
    return __motif_losses(Q' * (A * Q), M, lambda, schur_penalty)
end

function __motif_losses(T, M, lambda)
    schur = zero(eltype(T))
    motif = zero(eltype(T))
    for j in axes(T, 2), i in axes(T, 1)
        t = T[i, j]
        if i < j
            schur += t^2
        end
        motif += (M[i, j] * t)^2
    end
    return (schur = schur, motif = motif, total = lambda * schur + (1 - lambda) * motif)
end

__motif_losses(T, M, lambda, ::RealSchurPenalty) = __motif_losses(T, M, lambda)
function __motif_losses(T, M, lambda, penalty::ComplexSchurPenalty)
    w = penalty.first_superdiag_weight
    schur = zero(eltype(T))
    motif = zero(eltype(T))
    for j in axes(T, 2), i in axes(T, 1)
        t = T[i, j]
        if j > i + 1
            schur += t^2
        elseif j == i + 1
            schur += w * abs(t)
        end
        motif += (M[i, j] * t)^2
    end
    return (schur = schur, motif = motif, total = lambda * schur + (1 - lambda) * motif)
end

# dL/dT for the combined loss: 2 * (lambda * [i < j] * t + (1 - lambda) * m * (m * t))
# with t = T[i, j] and m = M[i, j]. Evaluated as m * (m * t) in floating point:
# integer weights cannot overflow, and a huge weight times a zero entry gives 0,
# not Inf * 0 = NaN.
function __gradient_wrt_T!(GT, T, M, lambda)
    for j in axes(T, 2), i in axes(T, 1)
        t = T[i, j]
        m = float(M[i, j])
        g = (1 - lambda) * (m * (m * t))
        if i < j
            g += lambda * t
        end
        GT[i, j] = 2 * g
    end
    return GT
end

__gradient_wrt_T!(GT, T, M, lambda, ::RealSchurPenalty) = __gradient_wrt_T!(GT, T, M, lambda)
# Complex family: 2*lambda*t above the first superdiagonal, and the chosen subgradient
# lambda*w*sign(t) on it, with sign(0) = 0 (not a derivative at a zero entry).
function __gradient_wrt_T!(GT, T, M, lambda, penalty::ComplexSchurPenalty)
    w = penalty.first_superdiag_weight
    for j in axes(T, 2), i in axes(T, 1)
        t = T[i, j]
        m = float(M[i, j])
        g = 2 * ((1 - lambda) * (m * (m * t)))
        if j > i + 1
            g += 2 * lambda * t
        elseif j == i + 1
            g += lambda * w * sign(t)
        end
        GT[i, j] = g
    end
    return GT
end

"""
    motif_egrad(A, M, lambda, Q; schur_penalty = RealSchurPenalty())

Ambient (Euclidean) gradient of `motif_losses(A, M, lambda, Q).total` with respect to
the matrix `Q`, valid for any square `Q`; `M` and `Q` must have the size of `A`. With `G_T = dL/dT`,
`grad_Q L = A * Q * G_T' + A' * Q * G_T`. Conversion to a Riemannian gradient happens
only at the solver boundary.

With `ComplexSchurPenalty`, `lambda > 0` and `w > 0`, the absolute term enters `G_T` as
the chosen subgradient `lambda * w * sign(T[i, i + 1])` with `sign(0) = 0`. Where a
first-superdiagonal entry is zero the result is that chosen ambient subgradient, not
necessarily a derivative: its directional slope can differ from the one-sided derivatives.
"""
function motif_egrad(A, M, lambda, Q; schur_penalty = RealSchurPenalty())
    __check_evaluation_sizes(A, M, Q)
    AQ = A * Q
    T = Q' * AQ
    GT = __gradient_wrt_T!(similar(T), T, M, lambda, schur_penalty)
    return AQ * GT' + A' * (Q * GT)
end

"""
    MotifWorkspace(Q)

Per-restart buffers for the allocation-free loss and gradient kernels, plus
evaluation counters. Owned by exactly one restart; never shared across restarts.
`__similarity!` reuses the forward products of its previous call when called again
with an `A` and basis equal entry for entry (see `__similarity!`), which returns the same
bits as recomputing, so results never depend on a previous call. Despite the name, it
serves every objective of `T = Q' * A * Q`: the motif, EPG and entrywise-L1 kernels
(through `__similarity!` and `__pullback!`).
"""
struct MotifWorkspace{TM <: AbstractMatrix}
    AQ::TM
    T::TM
    GT::TM
    QGT::TM
    Q::TM                          # basis and matrix of the stored forward products
    A::TM
    stored::Base.RefValue{Bool}    # AQ and T hold the products of Q and A
    cost_evaluations::Base.RefValue{Int}
    gradient_evaluations::Base.RefValue{Int}
end

function MotifWorkspace(Q::AbstractMatrix)
    return MotifWorkspace(fill!(similar(Q), 0), fill!(similar(Q), 0), fill!(similar(Q), 0),
        fill!(similar(Q), 0), fill!(similar(Q), 0), fill!(similar(Q), 0), Ref(false), Ref(0),
        Ref(0))
end

# The two private products shared by the in-place motif, EPG and entrywise-L1
# kernels. They are a mechanical extraction: the same `mul!` statements in the same
# order as the kernels previously wrote inline, so no formula or floating-point result
# changes. Evaluation counters stay in the calling kernels. Not a public framework.

# Forward products: AQ = A * Q, then T = Q' * AQ. A call whose A and Q have the workspace's
# array type and match the previous call's under isequal, entry by entry (signed zeros
# differ; NaN matches NaN, whatever its payload), keeps the stored products: the gradient
# at an accepted line-search point repeats the products of the last trial cost. Arrays of
# another type (a sparse copy, say) can multiply to different bits, so they are recomputed
# and not stored. The comparison costs O(n^2) against the products' O(n^3). Kernels only
# read AQ and T; code that writes them directly must set workspace.stored[] = false.
function __similarity!(workspace::MotifWorkspace{TM}, A, Q) where {TM}
    storable = A isa TM && Q isa TM
    storable && workspace.stored[] && isequal(workspace.Q, Q) && isequal(workspace.A, A) && return workspace
    workspace.stored[] = false
    mul!(workspace.AQ, A, Q)
    mul!(workspace.T, Q', workspace.AQ)
    storable || return workspace
    copyto!(workspace.Q, Q)
    copyto!(workspace.A, A)
    workspace.stored[] = true
    return workspace
end

# Ambient pullback G = AQ * GT' + A' * (Q * GT), from the workspace's GT (filled by the
# caller) and the AQ of the same evaluation. G must not alias Q or a workspace buffer.
function __pullback!(G, workspace::MotifWorkspace, A, Q)
    mul!(G, workspace.AQ, workspace.GT')
    mul!(workspace.QGT, Q, workspace.GT)
    mul!(G, A', workspace.QGT, true, true)
    return G
end

function __motif_cost!(workspace::MotifWorkspace, A, M, lambda, Q, penalty = RealSchurPenalty())
    __similarity!(workspace, A, Q)
    workspace.cost_evaluations[] += 1
    return __motif_losses(workspace.T, M, lambda, penalty).total
end

# Writes the ambient gradient into G (G must not alias Q or a workspace buffer).
function __motif_egrad!(G, workspace::MotifWorkspace, A, M, lambda, Q, penalty = RealSchurPenalty())
    __similarity!(workspace, A, Q)
    __gradient_wrt_T!(workspace.GT, workspace.T, M, lambda, penalty)
    __pullback!(G, workspace, A, Q)
    workspace.gradient_evaluations[] += 1
    return G
end

"""
    motif_score(T_hat, T_true; support_tol = 1e-6)

Fraction of the Frobenius energy of `T_hat` on the support of `T_true`
(paper Sec. 4 and Appendix D.1; support is `abs(T_true[i, j]) > support_tol`, with the
cutoff 1e-6 of Appendix D.1). The function scores whatever `T_hat` it is given; the
paper's Sec. 4 passes the noise-free input in the fitted basis, `Q_hat' * A0 * Q_hat`.
Returns `missing` when `T_hat` is zero, because the ratio is then undefined.
"""
function motif_score(T_hat, T_true; support_tol = 1e-6)
    size(T_hat) == size(T_true) || throw(ArgumentError(
        "T_hat and T_true must have the same size, got $(size(T_hat)) and $(size(T_true))"))
    total = sum(abs2, T_hat)
    iszero(total) && return missing
    on_support = zero(total)
    for j in axes(T_hat, 2), i in axes(T_hat, 1)
        if abs(T_true[i, j]) > support_tol
            on_support += T_hat[i, j]^2
        end
    end
    return on_support / total
end
