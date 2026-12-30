using SchurMOReplication
using Test
using LinearAlgebra
using Random

include("five_by_five_fixtures.jl")

# Independent index-rule score, rather than the package's motif kernel.
greedy_test_loss(T, M) = sum((M[i, j] * T[i, j])^2 for i in axes(T, 1), j in axes(T, 2))

function check_greedy_geometry(A, M, record)
    n = size(A, 1)
    tolerance = 200 * n * eps(eltype(A))
    @test record.valid
    @test norm(record.Q' * record.Q - I) <= tolerance
    @test norm(record.Q * record.T * record.Q' - A) <= tolerance * max(1, norm(A))
    @test record.orthogonality_error <= record.geometry_tolerance
    @test record.reconstruction_error <= record.geometry_tolerance
    @test record.T == record.Q' * (A * record.Q)
    @test record.motif_loss == greedy_test_loss(record.T, M)
    @test record.factor_motif_loss <= record.initial_factor_motif_loss
    # The algorithm selects the canonical factor, then recomputes the actual
    # transform once. Their costs agree at the scale of these reconstructions.
    cost_tolerance = tolerance * max(1, norm(A)^2 * maximum(M)^2)
    @test abs(record.motif_loss - record.factor_motif_loss) <= cost_tolerance
    @test record.motif_loss <= record.initial_factor_motif_loss + cost_tolerance
    @test all(<(0), diff(record.loss_history))
end

@testset "greedy real Schur: known 5x5 chain and accepted basis" begin
    A, M = Float64.(CHAIN_5.A), chain_mask(5)
    original_A, original_M = copy(A), copy(M)
    # Labels refer to the default lower LAPACK order, rather than sorted values.
    native_values = reverse(diag(schur(A).T))
    witness_order = sortperm(native_values)
    start = copy(witness_order)
    start[2], start[3] = start[3], start[2]
    untouched = greedy_schur(A, M; orders = [start], max_sweeps = 0, neighborhood = :adjacent_swaps).restarts[1]
    fit = greedy_schur(A, M; orders = [start], max_sweeps = 1, neighborhood = :adjacent_swaps)
    record = fit.restarts[1]
    @test fit.status == :ok && fit.selected == 1
    @test record.initial_order == start
    @test record.order == witness_order
    @test record.accepted_swaps == [2]
    @test record.sweeps == 1 && record.candidate_evaluations == 4
    @test record.stop == :max_sweeps
    @test record.failure === nothing
    @test untouched.stop == :max_sweeps
    @test untouched.candidate_evaluations == untouched.sweeps == 0
    @test untouched.factor_motif_loss > 1
    @test record.motif_loss <= RECOVERY_OBJECTIVE_GAP
    @test norm(record.Q - untouched.Q) > 0.1
    check_greedy_geometry(A, M, record)
    @test norm(record.Q * record.T' * record.Q' - A) > 1
    @test A == original_A && M == original_M && record.initial_order == start
end

@testset "one sweep compares the complete fixed-current neighborhood" begin
    A = [-1.0 0 0; 1 0 0; 0 2 1]
    M = chain_mask(3)
    initial = [1, 3, 2]
    # For n=3 enumerate every neighboring order directly, without using the
    # optimizer's candidate loop. max_sweeps=0 only constructs each Schur order.
    neighbors = [[3, 1, 2], [1, 2, 3]]
    candidates = greedy_schur(A, M; orders = neighbors, max_sweeps = 0, neighborhood = :adjacent_swaps)
    expected = candidates.restarts[candidates.selected]
    record = greedy_schur(A, M; orders = [initial], max_sweeps = 1, neighborhood = :adjacent_swaps).restarts[1]
    @test record.order == expected.order == [1, 2, 3]
    @test record.accepted_swaps == [2]
    @test record.candidate_evaluations == 2
    @test record.factor_motif_loss <= expected.factor_motif_loss + 1e-12
    check_greedy_geometry(A, M, record)
end

@testset "all swaps score every transposition (independent table of all 120 orders)" begin
    A, M = Float64.(CHAIN_5.A), chain_mask(5)
    # For distinct real eigenvalues the absolute entries of T_pi depend only on pi, so
    # every order's loss follows from orthonormalized eigenvectors, without trexc.
    native = reverse(diag(schur(A).T))                     # labels: default lower LAPACK order
    values, V = eigen(A)
    vectors = real.(V[:, [argmin(abs.(values .- v)) for v in native]])
    function table_loss(order)
        Z = Matrix(qr(vectors[:, reverse(order)]).Q)       # upper Schur basis of this order
        return greedy_test_loss((Z' * A * Z)[5:-1:1, 5:-1:1], M)
    end
    orders = [collect(o) for o in Iterators.product(ntuple(_ -> 1:5, 5)...) if allunique(o)]
    table = Dict(o => table_loss(o) for o in orders)
    swapped(o, p, q) = [k == p ? o[q] : k == q ? o[p] : o[k] for k in eachindex(o)]
    pairs = [[p, q] for p in 1:4 for q in (p + 1):5]       # the enumeration order
    # From this start adjacent swaps stop at a local minimum that all swaps leave.
    start = [4, 5, 1, 3, 2]
    adjacent = only(greedy_schur(A, M; orders = [start], max_sweeps = 100, neighborhood = :adjacent_swaps).restarts)
    r = only(greedy_schur(A, M; orders = [start], max_sweeps = 100, neighborhood = :all_swaps).restarts)
    @test adjacent.stop == :no_improvement && all(table[swapped(adjacent.order, k, k + 1)] >
        table[adjacent.order] for k in 1:4)
    @test r.neighborhood == :all_swaps && !haskey(r, :accepted_swaps) && r.stop == :no_improvement
    @test r.candidate_evaluations == 10 * r.sweeps && length(r.accepted_pairs) == r.sweeps - 1
    @test r.factor_motif_loss < table[adjacent.order] - 1
    order = copy(start)
    for (sweep, accepted) in enumerate([r.accepted_pairs; [nothing]])
        losses = [table[swapped(order, p, q)] for (p, q) in pairs]
        best, second = partialsort(losses, 1:2)
        if accepted === nothing                            # last sweep: a local minimum of all swaps
            @test best > table[order] && order == r.order
        else                                               # the lowest table loss, by a clear margin
            @test accepted == pairs[argmin(losses)] && best < table[order] && second - best > 0.1
            order = swapped(order, accepted...)
            @test isapprox(r.loss_history[sweep + 1], best; atol = 1e-10)
        end
    end
    check_greedy_geometry(A, M, r)
    # Exact ties go to the first pair in lexicographic order: from the identity both
    # [1, 4] and [2, 3] lower the loss from 72 to 40.
    D, W = Matrix(Diagonal([0.0, 1, 3, 2])), Matrix(Diagonal([3.0, 2, 0, 1]))
    tie = only(greedy_schur(D, W; orders = [collect(1:4)], max_sweeps = 1, neighborhood = :all_swaps).restarts)
    @test tie.loss_history == [72, 40] && tie.accepted_pairs == [[1, 4]]
end

@testset "explicit orders, ties, and finite budgets" begin
    A = Matrix(Diagonal([-3.0, -1, 2, 4]))
    # A zero mask gives exact ties: retain each supplied ordering and select the
    # first input restart. Nontrivial insertions exercise initial reordering.
    M = zeros(4, 4)
    orders = [[3, 1, 4, 2], [4, 2, 1, 3], [3, 1, 4, 2]]
    expected_values = reverse(diag(schur(A).T))
    before = copy(Random.default_rng())
    fit = greedy_schur(A, M; orders = orders, max_sweeps = 3, neighborhood = :adjacent_swaps)
    @test copy(Random.default_rng()) == before
    @test fit.selected == 1 && fit.status == :ok
    for (order, record) in zip(orders, fit.restarts)
        @test record.order == order
        @test diag(record.T) == expected_values[order]
        @test record.stop == :no_improvement
        @test record.sweeps == 1 && record.candidate_evaluations == 3
        @test isempty(record.accepted_swaps)
        @test record.loss_history == [0]
        check_greedy_geometry(A, M, record)
    end
    @test fit.restarts[1].Q == fit.restarts[3].Q
    @test fit.restarts[1].Q !== fit.restarts[3].Q
    @test fit.restarts[1].initial_order !== orders[1]
    @test fit.restarts[1].order !== fit.restarts[3].order
    again = greedy_schur(A, M; orders = orders, max_sweeps = 3, neighborhood = :adjacent_swaps)
    @test all(a.Q == b.Q && a.loss_history == b.loss_history
        for (a, b) in zip(fit.restarts, again.restarts))
    # Weighted masks use their squared entries, as in the original motif cost.
    weighted = fill(0.5, 4, 4)
    w = greedy_schur(A, weighted; orders = [[1, 2, 3, 4]], max_sweeps = 1,
        neighborhood = :adjacent_swaps).restarts[1]
    @test w.factor_motif_loss == sum(abs2, A) / 4
    @test isempty(w.accepted_swaps)
    check_greedy_geometry(A, weighted, w)
end

@testset "edge sizes, scales, and LAPACK scalar types" begin
    one = greedy_schur(reshape([3.0], 1, 1), zeros(1, 1);
        orders = [[1]], max_sweeps = 1, neighborhood = :adjacent_swaps).restarts[1]
    @test one.stop == :no_improvement && one.candidate_evaluations == 0
    @test one.T == reshape([3.0], 1, 1) && one.motif_loss == 0
    rng = Xoshiro(20261106)
    for FT in (Float32, Float64), n in (2, 5), scale in (1e-3, 1.0, 1e3)
        Q = Matrix(qr(randn(rng, FT, n, n)).Q)
        target = Matrix(Diagonal(FT.(1:n))) + diagm(-1 => fill(FT(2), n - 1))
        A = FT(scale) .* (Q * target * Q')
        M = FT.(chain_mask(n))
        fit = greedy_schur(A, M; orders = [collect(1:n), collect(n:-1:1)], max_sweeps = 2,
            neighborhood = :adjacent_swaps)
        @test fit.status == :ok
        for record in fit.restarts
            @test eltype(record.Q) == FT && eltype(record.T) == FT
            @test record.sweeps <= 2
            @test record.candidate_evaluations <= 2 * (n - 1)
            check_greedy_geometry(A, M, record)
        end
        @test fit.restarts[fit.selected].factor_motif_loss ==
            minimum(r.factor_motif_loss for r in fit.restarts)
    end
end

@testset "numerical failures remain explicit" begin
    A = Matrix(Diagonal([1e200, 1.0]))
    # Current score is finite, but its sole neighbor moves 1e200 into the mask.
    # This incomplete neighborhood cannot certify no improvement.
    partial = greedy_schur(A, [1.0 0; 0 0]; orders = [[1, 2]], max_sweeps = 1, neighborhood = :adjacent_swaps)
    r = partial.restarts[1]
    @test partial.status == :ok && partial.selected == 1 && r.valid
    @test r.stop == :incomplete_neighborhood
    @test r.failure.kind == :nonfinite_neighbor && r.failure.swap == 1
    @test r.order == [1, 2] && isempty(r.accepted_swaps)
    @test r.candidate_evaluations == 1 && r.motif_loss == 1
    failed = greedy_schur(A, ones(2, 2); orders = [[1, 2], [2, 1]], max_sweeps = 1, neighborhood = :adjacent_swaps)
    @test failed.status == :all_failed && failed.selected === nothing
    @test all(!r.valid && r.stop == :nonfinite_initial_loss for r in failed.restarts)
    # A stale orthogonal basis can still reconstruct A using its own actual
    # transform. Verify that eligibility checks the LAPACK factor/basis pairing.
    B = [-1.0 0 0; 1 0 0; 0 2 1]
    F = schur(B)
    stale_Q = copy(F.Z)
    reordered_T, reordered_Q = copy(F.T), copy(F.Z)
    LinearAlgebra.LAPACK.trexc!(LinearAlgebra.BlasInt(3), LinearAlgebra.BlasInt(2),
        reordered_T, reordered_Q)
    stale = SchurMOReplication.__greedy_record(1, B, chain_mask(3), reordered_T, stale_Q,
        [1, 2, 3], [2, 1, 3], 0.0, 1, 2, [1], [0.0], :max_sweeps, nothing; neighborhood = :adjacent_swaps)
    @test !stale.valid && stale.stop == :invalid_geometry
    @test stale.orthogonality_error <= stale.geometry_tolerance
    @test stale.reconstruction_error > stale.geometry_tolerance
    nonorthogonal = SchurMOReplication.__greedy_record(1, B, chain_mask(3), F.T, 2 * F.Z,
        [1, 2, 3], [1, 2, 3], 0.0, 0, 0, Int[], [0.0], :max_sweeps, nothing; neighborhood = :adjacent_swaps)
    @test !nonorthogonal.valid && nonorthogonal.failure.kind == :invalid_geometry
    @test nonorthogonal.orthogonality_error > nonorthogonal.geometry_tolerance
end

@testset "greedy rejects inputs outside its declared domain" begin
    A, M = [1.0 0; 1 2], chain_mask(2)
    fit(A, M; orders = [[1, 2]], max_sweeps = 1) =
        greedy_schur(A, M; orders, max_sweeps, neighborhood = :adjacent_swaps)
    @test_throws ArgumentError fit(zeros(0, 0), zeros(0, 0))
    @test_throws ArgumentError fit(ones(2, 3), M)
    @test_throws ArgumentError fit(A, zeros(3, 3))
    @test_throws ArgumentError fit(complex.(A), M)
    @test_throws ArgumentError fit(A, complex.(M))
    @test_throws ArgumentError fit([NaN 0; 0 1], M)
    @test_throws ArgumentError fit(A, [-1.0 0; 0 0])
    @test_throws ArgumentError fit(A, [Inf 0; 0 0])
    @test_throws ArgumentError fit(BigFloat.(A), M)
    @test_throws ArgumentError fit(Float64.(COMPLEX_BASELINE_5.A), chain_mask(5);
        orders = [collect(1:5)])
    @test_throws ArgumentError fit(Float64.(NILPOTENT_5.A), chain_mask(5);
        orders = [collect(1:5)])
    @test_throws ArgumentError fit(A, M; orders = [])
    @test_throws ArgumentError fit(A, M; orders = [[1]])
    @test_throws ArgumentError fit(A, M; orders = [[1, 1]])
    @test_throws ArgumentError fit(A, M; orders = [[0, 2]])
    @test_throws ArgumentError fit(A, M; orders = [[1.0, 2.0]])
    @test_throws ArgumentError fit(A, M; max_sweeps = -1)
    @test_throws ArgumentError fit(A, M; max_sweeps = Inf)
    @test_throws ArgumentError greedy_schur(A, M; orders = [[1, 2]], max_sweeps = 1, neighborhood = :adjacent)
end

@testset "repeated zero eigenvalues are rejected whatever their signs" begin
    M = chain_mask(2)
    scalar(X) = greedy_schur(X, M; orders = [[1, 2]], max_sweeps = 1, neighborhood = :all_swaps)
    blocks(X) = greedy_schur_blocks(X, M; block_orders = [[1, 2]], angle_grid = [0.0],
        max_sweeps = 1, max_angle_sweeps = 1, neighborhood = :all_swaps)
    for solve in (scalar, blocks)
        @test_throws ArgumentError solve([0.0 1; 0 -0.0])
        @test_throws ArgumentError solve([0.0 1; 0 0.0])
        # Distinct values stay eligible however close they are.
        @test solve([1.0 1; 0 nextfloat(1.0)]).status == :ok
    end
    distinct = SchurMOReplication.__greedy_distinct
    @test !distinct([complex(1.0, 0.0), complex(1.0, -0.0)])
    @test distinct([complex(0.0, 1.0), complex(-0.0, -1.0)])
    @test distinct([0.0, nextfloat(0.0)])
end
