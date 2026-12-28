# Real-spectrum greedy baseline after Appendix C, Algorithm 4 of arXiv:2612.02840v1.
# Score every move of the neighborhood of the same current ordering, then accept
# the lowest strict improvement. The neighborhood is the adjacent transpositions or,
# as in the paper (Sec. 4 and Algorithm 4), every transposition. The LAPACK-updated
# basis is carried together with every accepted factor (Q_best in Algorithm 4).

"""
    greedy_schur(A, M; orders, max_sweeps, neighborhood)

Greedy Schur reordering for distinct real eigenvalues. `orders` is an explicit
ordered collection of permutations of `1:n`, relative to the default LAPACK Schur
order after conversion to the lower convention. No random starts are generated.
`max_sweeps` is a required nonnegative integer: the paper's Algorithm 4 loops until
no update and states no cap. Restarts are the caller's `orders`; the paper's scaling
and noise experiments use ten (Table D1).

`neighborhood` is required: `:adjacent_swaps` scores the n - 1 swaps of adjacent
lower positions (k, k + 1); `:all_swaps` scores all n(n - 1)/2 transpositions of
lower positions (p, q), p < q, in lexicographic order, each built from the current
factor by two `trexc!` moves (one when q = p + 1, bitwise the adjacent candidate).
Each sweep evaluates the whole neighborhood of its current ordering and accepts the
first lowest strict decrease of the unweighted motif cost. Canonical upper Schur
factors are reordered with LAPACK `trexc!`; they are reversed for lower-convention
scoring. Selection uses `factor_motif_loss`, the cost Algorithm 4 scores. Each record
also returns the actual `T = Q' * (A * Q)` and its `motif_loss`, rather than a
triangular projection. These two costs can differ by rounding.

Returns `(status, selected, restarts)`. Records carry `neighborhood` and the accepted
moves: `accepted_swaps` (the integers k) under `:adjacent_swaps`, `accepted_pairs`
(two-element vectors [p, q]) under `:all_swaps`. An incomplete numerical neighborhood is
reported explicitly and is never called a no-improvement stop. An endpoint is
eligible only if finite, orthogonal, and reconstructing A within
`200*n*eps*max(1, norm(A))` in Frobenius norm (the orthogonality error is absolute). The reconstruction
check uses the LAPACK factor, before recomputing the actual transform. Unexpected
errors propagate. Complex or repeated returned Schur eigenvalues are rejected.
"""
function greedy_schur(A::AbstractMatrix, M::AbstractMatrix; orders, max_sweeps, neighborhood)
    __greedy_check_inputs(A, M, max_sweeps, neighborhood)
    starts = __greedy_orders(orders, size(A, 1))
    matrix, mask = __greedy_lapack_inputs(A, M)
    factor, failed = __greedy_factor(matrix, mask, starts; neighborhood)
    failed === nothing || return failed
    all(isreal, factor.values) || throw(ArgumentError(
        "greedy_schur currently supports only real 1x1 Schur blocks"))
    __greedy_distinct(factor.values) || throw(ArgumentError(
        "greedy_schur requires distinct returned Schur eigenvalues"))
    records = [__greedy_restart(index, matrix, mask, factor.T, factor.Z, order,
        max_sweeps; neighborhood) for (index, order) in enumerate(starts)]
    selected = nothing
    for index in eachindex(records)
        record = records[index]
        if record.valid && (selected === nothing ||
                record.factor_motif_loss < records[selected].factor_motif_loss)
            selected = index
        end
    end
    return (status = selected === nothing ? :all_failed : :ok, selected = selected,
        restarts = records)
end

# Distinct numeric values. `allunique` separates -0.0 from 0.0; adding zero(x) makes both
# (in the real and imaginary parts) 0.0 and changes no other value.
__greedy_distinct(values) = allunique([x + zero(x) for x in values])

# Input validation shared with greedy_schur_blocks, moved unchanged and called in
# the original order (inputs, orders, LAPACK conversion); the neighborhood is checked last.
function __greedy_check_inputs(A, M, max_sweeps, neighborhood)
    eltype(A) <: Real || throw(ArgumentError("A must have real entries"))
    n, m = size(A)
    n == m && n > 0 || throw(ArgumentError("A must be a nonempty square matrix"))
    size(M) == size(A) || throw(ArgumentError("M must have the size of A"))
    eltype(M) <: Real || throw(ArgumentError("M must have real entries"))
    all(isfinite, A) || throw(ArgumentError("A must have finite entries"))
    all(isfinite, M) && all(>=(0), M) || throw(ArgumentError(
        "M must have finite nonnegative entries"))
    max_sweeps isa Integer && max_sweeps >= 0 || throw(ArgumentError(
        "max_sweeps must be a nonnegative integer"))
    __greedy_moves(neighborhood, 0)                                # validates the value only
    return nothing
end

# Candidate moves as pairs of lower positions p < q: the adjacent swaps (k, k + 1), or
# every transposition in lexicographic order. The published text leaves the order
# unstated; it matters only for exact ties (the first strict best wins).
function __greedy_moves(neighborhood, m)
    neighborhood === :adjacent_swaps && return [(k, k + 1) for k in 1:(m - 1)]
    neighborhood === :all_swaps && return [(p, q) for p in 1:(m - 1) for q in (p + 1):m]
    throw(ArgumentError("neighborhood must be :adjacent_swaps or :all_swaps"))
end

function __greedy_orders(orders, n; name = "orders")
    starts = [collect(order) for order in orders]
    isempty(starts) && throw(ArgumentError("$name must contain at least one permutation"))
    for order in starts
        length(order) == n && all(x -> x isa Integer && 1 <= x <= n, order) &&
            allunique(order) || throw(ArgumentError("each order must be a permutation of 1:$n"))
    end
    return [Int.(order) for order in starts]
end

function __greedy_lapack_inputs(A, M)
    matrix = float.(Matrix(A))
    eltype(matrix) <: Union{Float32, Float64} || throw(ArgumentError(
        "A must convert to a LAPACK Float32 or Float64 matrix"))
    mask = float.(Matrix(M))
    return matrix, mask
end

# LAPACK's real Schur factor, or on its documented numerical failure the all-failed
# result with one ineligible record per order. `factorize` is replaced only in tests;
# `audit` adds the canonical-state fields (greedy_schur_blocks).
function __greedy_factor(matrix, mask, starts; neighborhood, factorize = LinearAlgebra.schur, audit = false)
    try
        return factorize(matrix), nothing
    catch failure
        failure isa LinearAlgebra.LAPACKException || rethrow()
        records = [__greedy_record(index, matrix, mask, nothing, nothing,
            order, order, nothing, 0, 0, Int[], Float64[], :schur_failure,
            (kind = :lapack_schur, info = failure.info); neighborhood, eligible = false, audit)
            for (index, order) in enumerate(starts)]
        return nothing, (status = :all_failed, selected = nothing, restarts = records)
    end
end

# LAPACK overwrites both arrays. Only its documented numerical failure is caught;
# callers use copies, so an unsuccessful proposal cannot modify the current state.
function __greedy_trexc!(T, Q, from, to)
    try
        LinearAlgebra.LAPACK.trexc!(LinearAlgebra.BlasInt(from),
            LinearAlgebra.BlasInt(to), T, Q)
    catch failure
        failure isa LinearAlgebra.LAPACKException || rethrow()
        return failure.info
    end
    return nothing
end

# `audit` (greedy_schur_blocks only) is passed to every record; the default is the
# scalar entry's record, unchanged.
function __greedy_restart(index, A, M, base_T, base_Q, initial_order, max_sweeps; neighborhood, audit = false)
    n = size(A, 1)
    T, Q = copy(base_T), copy(base_Q)
    order = copy(initial_order)
    upper_labels = collect(n:-1:1)
    # Desired lower order is the reverse of the canonical upper order. Move one
    # scalar block at a time and update its label by the same insertion.
    for (to, label) in enumerate(reverse(order))
        from = findfirst(==(label), upper_labels)
        if from != to
            info = __greedy_trexc!(T, Q, from, to)
            info === nothing || return __greedy_record(index, A, M, T, Q,
                initial_order, reverse(upper_labels), nothing, 0, 0, Int[],
                Float64[], :initial_reorder_failure,
                (kind = :lapack_initial_reorder, info = info, from = from, to = to);
                neighborhood, eligible = false, audit)
            insert!(upper_labels, to, popat!(upper_labels, from))
        end
    end
    lower = n:-1:1
    # Reuse the motif kernel; lambda is irrelevant because only .motif is read.
    initial_loss = __motif_losses(view(T, lower, lower), M, 0).motif
    history = [initial_loss]
    adjacent = neighborhood === :adjacent_swaps
    moves = __greedy_moves(neighborhood, n)
    swaps = adjacent ? Int[] : Vector{Int}[]
    if !all(isfinite, T) || !all(isfinite, Q) || !isfinite(initial_loss)
        return __greedy_record(index, A, M, T, Q, initial_order, order,
            initial_loss, 0, 0, swaps, history, :nonfinite_initial_loss,
            (kind = :nonfinite_initial,); neighborhood, eligible = false, audit)
    end
    current_loss = initial_loss
    sweeps, evaluations = 0, 0
    stop, failure = :max_sweeps, nothing
    for sweep in 1:max_sweeps
        sweeps = sweep
        best_loss, best_move = current_loss, nothing
        best_T, best_Q = T, Q
        for (p, q) in moves
            # Lower positions p < q are upper positions a = n - q + 1 < b = n - p + 1:
            # move b up to a, then the scalar now at a + 1 (originally at a) down to b.
            a, b = n - q + 1, n - p + 1
            move = adjacent ? (; swap = p) : (; pair = [p, q])
            candidate_T, candidate_Q = copy(T), copy(Q)
            info = __greedy_trexc!(candidate_T, candidate_Q, b, a)
            if info === nothing && b > a + 1
                info = __greedy_trexc!(candidate_T, candidate_Q, a + 1, b)
            end
            evaluations += 1
            if info !== nothing
                failure = (; kind = :lapack_neighbor, info = info, sweep = sweep, move...)
                break
            end
            candidate_loss = __motif_losses(view(candidate_T, lower, lower), M, 0).motif
            if !all(isfinite, candidate_T) || !all(isfinite, candidate_Q) ||
                    !isfinite(candidate_loss)
                failure = (; kind = :nonfinite_neighbor, sweep = sweep, move...)
                break
            end
            if candidate_loss < best_loss
                best_loss, best_move = candidate_loss, (p, q)
                best_T, best_Q = candidate_T, candidate_Q
            end
        end
        if failure !== nothing
            stop = :incomplete_neighborhood
            break
        elseif best_move === nothing
            stop = :no_improvement
            break
        end
        T, Q, current_loss = best_T, best_Q, best_loss
        p, q = best_move
        order[p], order[q] = order[q], order[p]
        push!(swaps, adjacent ? p : [p, q])
        push!(history, current_loss)
    end
    return __greedy_record(index, A, M, T, Q, initial_order, order, initial_loss,
        sweeps, evaluations, swaps, history, stop, failure; neighborhood, audit)
end

# `rotation` (greedy_schur_blocks only) is a vector of disjoint lower-coordinate
# Givens rotations of the complex blocks: the basis is Z F R and the scored factor
# R' (F U F) R. With `rotation === nothing` this is the scalar branch, unchanged.
# `audit` (greedy_schur_blocks only) appends owned copies of the canonical upper
# factor and basis and the rotations actually applied. `swaps` holds the accepted
# moves of `neighborhood`: integers k (adjacent) or pairs [p, q] (all swaps); an
# empty `Int[]` serves both.
function __greedy_record(index, A, M, upper_T, upper_Q, initial_order, order,
        initial_loss, sweeps, evaluations, swaps, history, stop, failure;
        neighborhood, eligible = true, rotation = nothing, audit = false)
    if upper_T === nothing
        Q, T, factor_loss, actual_loss = nothing, nothing, nothing, nothing
        orthogonality_error, reconstruction_error, geometry_tolerance = nothing, nothing, nothing
        valid = false
    else
        lower = size(A, 1):-1:1
        Q = upper_Q[:, lower]
        rotation === nothing || foreach(G -> LinearAlgebra.rmul!(Q, G), rotation)
        T = Q' * (A * Q)
        factor_loss = rotation === nothing ? __motif_losses(view(upper_T, lower, lower), M, 0).motif :
            __motif_losses(__greedy_rotated(upper_T[lower, lower], rotation), M, 0).motif
        actual_loss = __motif_losses(T, M, 0).motif
        orthogonality_error = LinearAlgebra.norm(Q' * Q - I)
        # Check the paired canonical factor: using the recomputed T here would
        # miss a stale basis paired with an accepted Schur reorder.
        reconstruction_error = LinearAlgebra.norm(upper_Q * upper_T * upper_Q' - A) /
            max(1, LinearAlgebra.norm(A))
        geometry_tolerance = 200 * size(A, 1) * eps(eltype(Q))
        finite = all(isfinite, Q) && all(isfinite, T) &&
            isfinite(factor_loss) && isfinite(actual_loss) &&
            isfinite(orthogonality_error) && isfinite(reconstruction_error)
        geometry_valid = orthogonality_error <= geometry_tolerance &&
            reconstruction_error <= geometry_tolerance
        valid = eligible && finite && geometry_valid
        if eligible && !finite
            stop = :nonfinite_endpoint
            failure = (kind = :nonfinite_endpoint,)
        elseif eligible && !geometry_valid
            stop = :invalid_geometry
            failure = (kind = :invalid_geometry,)
        end
    end
    # Adjacent records keep accepted_swaps unchanged; all-swaps records name the pairs.
    accepted = neighborhood === :adjacent_swaps ? (; accepted_swaps = copy(swaps)) :
        (; accepted_pairs = Vector{Int}[collect(pair) for pair in swaps])
    record = (; index = index, initial_order = copy(initial_order), order = copy(order),
        Q = Q, T = T, initial_factor_motif_loss = initial_loss,
        factor_motif_loss = factor_loss, motif_loss = actual_loss, valid = valid,
        orthogonality_error = orthogonality_error, reconstruction_error = reconstruction_error,
        geometry_tolerance = geometry_tolerance, sweeps = sweeps,
        candidate_evaluations = evaluations, neighborhood = neighborhood, accepted...,
        loss_history = copy(history), stop = stop, failure = failure)
    audit || return record
    return merge(record, (canonical_T = upper_T === nothing ? nothing : copy(upper_T),
        canonical_Q = upper_Q === nothing ? nothing : copy(upper_Q),
        rotations = rotation === nothing ? LinearAlgebra.Givens{eltype(A)}[] : copy(rotation)))
end
