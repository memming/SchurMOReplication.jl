# External nonsmooth diagnostic for EPG endpoints. It is not part of fit_epg or of
# any stopping rule, and it never reports stationarity.

"""
    epg_givens_probe(A, M, lambda_neg, lambda_sparse, Q; zero_tol, margin)

Probe a basis `Q` of the paper's Appendix F objective (see `epg_losses`) along every
Givens curve `Q * exp(s * theta * K_ij)`, `i < j`, `s = +1` and `-1`, where `K_ij` has
`+1` at `(i, j)` and `-1` at `(j, i)`. The direction `dQ = s * Q * K_ij` changes
only columns `i` and `j`. For each curve it evaluates an upper bound on the
one-sided derivative at `theta = 0+`:

    D = <E, dQ> + lambda_sparse * (sum over |Q[k, l]| > zero_tol of sign(Q[k, l]) * dQ[k, l]
                                   + sum over |Q[k, l]| <= zero_tol of |dQ[k, l]|)

with `E` the Euclidean gradient of the smooth terms. Entries at or near zero are
charged their worst case `+|dQ[k, l]|`, so a near-kink entry can only raise `D`.
Cost: one `O(n^3)` gradient, then `O(n)` per pair and direction.

Returns `(; status, pair, direction, slope, smooth_slope, sparsity_slope,
near_zero, pairs, zero_tol, margin)`:
`:numerical_descent_indicated` when the smallest `D` is below `-margin`,
`:nonfinite` when `Q`, the gradient or a slope is not finite, and otherwise
`:inconclusive`. `pair`, `direction` and the slopes describe the smallest `D`
(ties to the first pair in lexicographic order, `+1` before `-1`). This is
floating-point numerical evidence with the stated `zero_tol` and `margin`; it
is not a certificate of descent beyond that accounting, and an inconclusive
result does not establish stationarity. `zero_tol` and `margin` have no
defaults and are recorded in the result.

Point domain: `Q` must be a real `Float64` matrix, as for the fits; anything else
throws `ArgumentError` before any matrix arithmetic. The probe does not check
geometry: callers must pass only valid fitted endpoints (`record.valid`, an
orthogonal basis with determinant +1). A `Float64` `Q` with nonfinite entries
returns `:nonfinite`.
"""
function epg_givens_probe(A, M, lambda_neg, lambda_sparse, Q; zero_tol, margin)
    objective = EPGObjective(A, M, lambda_neg, lambda_sparse)
    n = size(objective.A, 1)
    size(Q) == (n, n) || throw(ArgumentError("Q must be $n x $n, got $(size(Q))"))
    eltype(Q) == Float64 || throw(ArgumentError(
        "Q must be a real Float64 basis (a valid fitted endpoint), got element type $(eltype(Q))"))
    for (name, value) in (("zero_tol", zero_tol), ("margin", margin))
        value isa Real && isfinite(value) && value >= 0 || throw(ArgumentError(
            "$name must be a finite nonnegative real number, got $value"))
    end
    near_zero = count(x -> !(abs(x) > zero_tol), Q)
    result(status, pair = nothing, direction = 0, slope = NaN, smooth = NaN, sparsity = NaN) =
        (; status, pair, direction, slope, smooth_slope = smooth, sparsity_slope = sparsity,
            near_zero, pairs = div(n * (n - 1), 2), zero_tol, margin)
    all(isfinite, Q) || return result(:nonfinite)
    AQ = objective.A * Q
    T = Q' * AQ
    GT = __epg_gradient_wrt_T!(similar(T), T, objective.mask, objective.lambda_neg)
    E = AQ * GT' + objective.A' * (Q * GT)
    all(isfinite, E) || return result(:nonfinite)
    best = nothing
    for i in 1:(n - 1), j in (i + 1):n
        # <E, Q * K_ij>: (Q * K_ij)[:, i] = -Q[:, j] and (Q * K_ij)[:, j] = Q[:, i].
        smooth_plus = zero(eltype(E))
        for k in 1:n
            smooth_plus += E[k, j] * Q[k, i] - E[k, i] * Q[k, j]
        end
        for s in (1, -1)
            sparsity = zero(eltype(Q))
            for k in 1:n
                for (x, d) in ((Q[k, i], -s * Q[k, j]), (Q[k, j], s * Q[k, i]))
                    sparsity += abs(x) > zero_tol ? sign(x) * d : abs(d)
                end
            end
            smooth = s * smooth_plus
            slope = smooth + objective.lambda_sparse * sparsity
            isfinite(slope) || return result(:nonfinite, (i, j), s)
            if best === nothing || slope < best.slope
                best = (pair = (i, j), direction = s, slope = slope, smooth = smooth,
                    sparsity = objective.lambda_sparse * sparsity)
            end
        end
    end
    best === nothing && return result(:inconclusive)
    status = best.slope < -margin ? :numerical_descent_indicated : :inconclusive
    return result(status, best.pair, best.direction, best.slope, best.smooth, best.sparsity)
end
