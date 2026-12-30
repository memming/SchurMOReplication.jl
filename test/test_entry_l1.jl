using SchurMOReplication
using SchurMOReplication: EntryL1Objective, SmoothedEntryL1Objective
using Test
using LinearAlgebra
using Random
import Manifolds, Manopt

# Focused checks of the entrywise L1 objective (Appendix J of arXiv:2612.02840v1).
# Exact five-by-five certificates are kept separate from optimizer outcomes.

E(n, i, j) = (X = zeros(n, n); X[i, j] = 1.0; X)
const FAN = E(5, 3, 1) + E(5, 3, 2)                 # two-input fan, A31 = A32 = 1
const TRIDIAG = [i == j ? 3 : abs(i - j) == 1 ? 1 : 0 for i in 1:5, j in 1:5]   # Int on purpose
# Q * exp(theta * K) for the Givens generator on columns (1, 2); det +1.
function plane(theta; n = 5)
    Q = Matrix(1.0I, n, n)
    c, s = cos(theta), sin(theta)
    Q[1, 1], Q[1, 2], Q[2, 1], Q[2, 2] = c, -s, s, c
    return Q
end
l1(A, Q) = entry_l1_losses(A, Q).entry_l1
skew_part(Q, G) = (X = Q' * G; (X - X') / 2)
haar(rng, n; sign = 1) = (Q = Matrix(qr(randn(rng, n, n)).Q); det(Q) * sign < 0 && (Q[:, 1] .*= -1); Q)
fields(r) = (r.start, r.Q, r.T, r.losses, r.gradient_norm, r.orthogonality_error, r.determinant,
    r.stop, r.iterations, r.cost_evaluations, r.gradient_evaluations, r.valid)
# Function barriers so @allocated measures only the kernel call.
cost_allocations(ws, A, Q) = @allocated SchurMOReplication.__entry_l1_cost!(ws, A, Q)
gradient_allocations(G, ws, A, Q) = @allocated SchurMOReplication.__entry_l1_egrad!(G, ws, A, Q)

@testset "entry L1: exact five-by-five certificates" begin
    # Fan: planted L1 2; the 45-degree source-plane rotation merges both inputs into one
    # entry sqrt(2), which attains the nuclear-norm lower bound: a global minimum.
    Id = Matrix(1.0I, 5, 5)
    @test entry_l1_losses(FAN, Id) == (entry_l1 = 2.0, total = 2.0)
    W = plane(pi / 4)
    T = W' * FAN * W
    @test det(W) > 0 && isapprox(T[3, 1], sqrt(2)) && isapprox(norm(T - sqrt(2) * E(5, 3, 1)), 0; atol = 1e-15)
    @test isapprox(l1(FAN, W), sqrt(2); rtol = 1e-15) && isapprox(sum(svdvals(FAN)), sqrt(2); rtol = 1e-15)
    # Along that rotation the loss is 2 cos(theta): the planted basis is not a minimum.
    @test isapprox(l1(FAN, plane(0.1)), 2cos(0.1); rtol = 1e-14) && l1(FAN, plane(0.1)) < 2 - 1e-3
    # Symmetric tridiagonal (Int input, promoted): 23 at the planted basis with 13
    # nonzeros; the eigenbasis attains trace = nuclear norm = 15 with 5 nonzeros.
    @test entry_l1_losses(TRIDIAG, Id) == (entry_l1 = 23.0, total = 23.0)
    @test entry_l1_losses(TRIDIAG, Matrix{Int}(I, 5, 5)).entry_l1 === 23.0
    @test count(!iszero, TRIDIAG) == 13
    V = eigvecs(Symmetric(float(TRIDIAG)))
    @test isapprox(l1(TRIDIAG, V), 15; rtol = 1e-13) && isapprox(sum(svdvals(TRIDIAG)), 15; rtol = 1e-14)
    @test count(t -> abs(t) > 1e-12, V' * TRIDIAG * V) == 5
    # Zero A: zero loss and zero gradient at any square Q (no penalty on Q).
    Qn = randn(Xoshiro(20261108), 5, 5)
    @test entry_l1_losses(zeros(5, 5), Qn) == (entry_l1 = 0.0, total = 0.0)
    @test iszero(entry_l1_egrad(zeros(5, 5), Qn))
    for bad in (complex.(FAN), FAN[:, 1:4], [FAN[1:4, :]; fill(NaN, 1, 5)], fill(Inf, 2, 2))
        @test_throws ArgumentError EntryL1Objective(bad)
    end
end

@testset "entry L1: chosen subgradient, finite differences, kink, kernels" begin
    rng = Xoshiro(20261108)
    A, Q, D = randn(rng, 5, 5), randn(rng, 5, 5), randn(rng, 5, 5)    # non-orthogonal Q, non-tangent D
    @test minimum(abs, Q' * A * Q) > 1e-2                                  # away from the kinks
    G = entry_l1_egrad(A, Q)
    h = 1e-6
    @test isapprox((l1(A, Q + h * D) - l1(A, Q - h * D)) / (2h), dot(G, D); rtol = 1e-6)
    # One-sided kink at the planted fan basis, where 23 entries of T are exactly zero:
    # the forward slope is <G, D> plus the absolute first-order change of every zero
    # entry, so it exceeds the slope of the chosen subgradient (sign(0) = 0).
    Id = Matrix(1.0I, 5, 5)
    Gk = entry_l1_egrad(FAN, Id)
    dT = D' * FAN + FAN * D
    expected = dot(Gk, D) + sum(abs(dT[i, j]) for i in 1:5, j in 1:5 if FAN[i, j] == 0)
    hk = 1e-7
    forward = (l1(FAN, Id + hk * D) - l1(FAN, Id)) / hk
    @test isapprox(forward, expected; atol = 1e-5) && forward > dot(Gk, D) + 1
    # The planted-basis trap: the projected chosen subgradient is exactly zero at the
    # planted fan (loss 2 > sqrt(2)) and tridiagonal (23 > 15) bases.
    @test iszero(skew_part(Id, Gk)) && iszero(skew_part(Id, entry_l1_egrad(TRIDIAG, Id)))
    # In-place kernels agree with the independent allocating forms and do not allocate.
    for AA in (A, rand(rng, -3:3, 5, 5))
        ws = SchurMOReplication.MotifWorkspace(Q)
        Gw = similar(Q)
        @test SchurMOReplication.__entry_l1_cost!(ws, AA, Q) == entry_l1_losses(AA, Q).total
        @test isapprox(SchurMOReplication.__entry_l1_egrad!(Gw, ws, AA, Q), entry_l1_egrad(AA, Q); rtol = 1e-13)
        @test ws.cost_evaluations[] == 1 && ws.gradient_evaluations[] == 1
    end
    ws, Gw = SchurMOReplication.MotifWorkspace(Q), similar(Q)
    cost_allocations(ws, A, Q); gradient_allocations(Gw, ws, A, Q)          # compile first
    @test cost_allocations(ws, A, Q) == 0 && gradient_allocations(Gw, ws, A, Q) == 0
    # Driver hooks route to the same formulas.
    o = EntryL1Objective(A)
    @test SchurMOReplication.__nonsmooth(o) && SchurMOReplication.__egrad(o, Q) == G
    @test SchurMOReplication.__cost!(SchurMOReplication.__workspace(o, Q), o, Q) == l1(A, Q)
    @test SchurMOReplication.__endpoint_losses(o, Q' * (A * Q), Q) == entry_l1_losses(A, Q)
    # Column-sign equivalence of the two determinant components, exact in floating point.
    U = haar(rng, 5)
    Dsign = Diagonal([-1.0, 1, 1, 1, 1])
    @test l1(A, U * Dsign) == l1(A, U) && entry_l1_egrad(A, U * Dsign) == entry_l1_egrad(A, U) * Dsign
end

@testset "sparsity_metrics: counts, retained energy, missing, validation" begin
    Tperm = E(5, 4, 1) + E(5, 4, 2)                 # the fan relabelled 3 -> 4: same circuit
    merged = sqrt(2) * E(5, 3, 1)                   # one edge: a different circuit
    @test motif_score(Tperm, FAN) == 0 && motif_score(merged, FAN) == 1
    m = sparsity_metrics(FAN; thresholds = [0.5, 0.8])
    @test m.entry_l1 == 2 && m.frobenius == sqrt(2) && m.l1_over_frobenius == 2 / sqrt(2)
    @test m.thresholds == [0.5, 0.8] && m.counts == [2, 0] && isapprox(m.retained, [1, 0])
    @test sparsity_metrics(Tperm; thresholds = [0.5, 0.8]) == m          # signed-permutation invariant
    mm = sparsity_metrics(merged; thresholds = [0.5])
    @test mm.entry_l1 < m.entry_l1 && mm.counts == [1] && mm.retained == [1.0]   # favors the merged circuit
    # Inclusive cutoff, caller order, scale invariance.
    D34 = [3 0; 0 4]
    d = sparsity_metrics(D34; thresholds = (0.8, 0.6, 0.61))
    @test d.frobenius == 5 && d.thresholds == [0.8, 0.6, 0.61] && d.counts == [1, 2, 1]
    @test isapprox(d.retained, [0.64, 1.0, 0.64]; rtol = 1e-15)
    @test sparsity_metrics(7.5 * D34; thresholds = [0.8, 0.6, 0.61]).counts == d.counts
    # Integer entries are promoted before absolute values: abs(typemin(Int)) would wrap.
    big = sparsity_metrics([typemin(Int) 1; 0 0]; thresholds = [0.5])
    @test big.entry_l1 > 9e18 && big.counts == [1]
    # Zero matrix: norms are zero and normalized quantities are missing, never perfect.
    z = sparsity_metrics(zeros(3, 3); thresholds = [0.1, 0.2])
    @test z.entry_l1 == 0 && z.frobenius == 0 && ismissing(z.l1_over_frobenius)
    @test length(z.counts) == length(z.retained) == 2 && all(ismissing, z.counts) && all(ismissing, z.retained)
    for thresholds in ([], [0.0], [-0.1], [Inf], [NaN], [true], [0.1, NaN])
        @test_throws ArgumentError sparsity_metrics(FAN; thresholds)
    end
    @test_throws UndefKeywordError sparsity_metrics(FAN)
    @test_throws ArgumentError sparsity_metrics([1.0 NaN]; thresholds = [0.1])
    @test_throws ArgumentError sparsity_metrics(complex.(FAN); thresholds = [0.1])
end

@testset "fit_entry_l1: components, trap, selection, certification, freshness" begin
    rng = Xoshiro(20261108)
    Id = Matrix(1.0I, 5, 5)
    starts = [Id, haar(rng, 5; sign = -1), haar(rng, 5)]
    saved = deepcopy(starts)
    solver = SolverOptions(max_iterations = 200)
    before = copy(Random.default_rng())
    fit = fit_entry_l1(FAN; starts, solver, smoothing = :none)
    @test copy(Random.default_rng()) == before
    @test fit.status == :ok && fit.nonsmooth && fit.subgradient_convention == :sign_zero_is_zero
    @test fit.certification == fill(:stopped_uncertified, 3)
    @test all(r -> r.valid && keys(r.losses) == (:entry_l1, :total), fit.restarts)
    @test [sign(r.determinant) for r in fit.restarts] == [1, -1, 1]           # components kept
    # Planted-basis trap: a valid, uncertified stop at loss 2, not the minimum sqrt(2).
    trap = fit.restarts[1]
    @test trap.losses.total == 2 && trap.Q == Id && trap.gradient_norm == 0
    # Every endpoint respects the nuclear-norm lower bound; Haar starts improve on their start.
    for r in fit.restarts
        @test r.losses.total >= sqrt(2) - 1e-12
        @test r.index == 1 || r.losses.total < l1(FAN, r.start)
    end
    totals = [r.losses.total for r in fit.restarts]
    @test fit.selected == argmin(totals) && selected_restart(fit) === fit.restarts[fit.selected]
    # Owned starts, fresh restarts, deterministic repeat.
    @test starts == saved && all(k -> fit.restarts[k].start == saved[k] && fit.restarts[k].start !== starts[k], 1:3)
    starts[2] .= 0
    @test fit.restarts[2].start == saved[2]
    again = fit_entry_l1(FAN; starts = saved, solver, smoothing = :none)
    @test isequal(fields.(again.restarts), fields.(fit.restarts))
    alone = fit_entry_l1(FAN; starts = saved[3:3], solver, smoothing = :none)
    @test isequal(fields(only(alone.restarts)), fields(fit.restarts[3]))
    # Tridiagonal: endpoints respect the trace (= nuclear norm) lower bound.
    tri = fit_entry_l1(TRIDIAG; starts = saved[2:3], solver, smoothing = :none)
    @test all(r -> r.valid && r.losses.total >= 15 - 1e-9, tri.restarts)
    # solver is required; a nonfinite start loss is a named, retained numerical failure.
    @test_throws UndefKeywordError fit_entry_l1(FAN; starts, smoothing = :none)
    failed = fit_entry_l1(fill(1e308, 3, 3); starts = [Matrix(1.0I, 3, 3)], solver, smoothing = :none)
    @test failed.status == :all_failed && failed.selected === nothing && selected_restart(failed) === nothing
    @test failed.certification == [:numerical_failure] && failed.restarts[1].stop == [:nonfinite_initial_cost]
end

@testset "smoothed entry L1: finite differences along a tangent direction, bracket" begin
    rng = Xoshiro(20261225)
    A, U = randn(rng, 4, 4), haar(rng, 4)
    K = (X = randn(rng, 4, 4); X - X')                    # U * K is tangent to O(4) at U
    epsilon = 0.1
    o = SmoothedEntryL1Objective(A, epsilon)
    L(Q) = SchurMOReplication.__endpoint_losses(o, Q' * (A * Q), Q).total
    ws, G = SchurMOReplication.MotifWorkspace(U), similar(U)
    SchurMOReplication.__egrad!(G, ws, o, U)
    @test !SchurMOReplication.__nonsmooth(o) && SchurMOReplication.__cost!(ws, o, U) == L(U) && SchurMOReplication.__egrad(o, U) == G
    # Central difference along the geodesic U * exp(t * K): truncation h^2 L''' / 6 and
    # roundoff eps(L) / h are both far below the tolerance here.
    h = 1e-5
    fd = (L(U * exp(h * K)) - L(U * exp(-h * K))) / (2h)
    @test isapprox(fd, dot(G, U * K); rtol = 1e-6)
    # sum(abs, T) <= L_eps <= sum(abs, T) + n^2 epsilon, with margins far above roundoff.
    for Q in (U, Matrix(1.0I, 4, 4))
        losses = SchurMOReplication.__endpoint_losses(o, Q' * (A * Q), Q)
        @test losses.entry_l1 == sum(abs, Q' * (A * Q)) && losses.epsilon == epsilon
        @test losses.entry_l1 <= losses.smoothed == losses.total <= losses.entry_l1 + 16 * epsilon
    end
    @test_throws ArgumentError SmoothedEntryL1Objective(A, 0.0)
    # Hand values at A = Q = I (n = 4) for every stage epsilon: T = I, so the loss is
    # 4 sqrt(1 + e^2) + 12 e and the ambient gradient is 2I / sqrt(1 + e^2), whose
    # tangent projection vanishes. Exact up to roundoff.
    Id = Matrix(1.0I, 4, 4)
    for e in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5)
        oe = SmoothedEntryL1Objective(Id, e)
        @test isapprox(SchurMOReplication.__endpoint_losses(oe, Id, Id).total, 4sqrt(1 + e^2) + 12e; rtol = 1e-14)
        @test isapprox(SchurMOReplication.__egrad(oe, Id), 2Id / sqrt(1 + e^2); rtol = 1e-14)
    end
end

# A test-owned matrix type, so that this override of the private endpoint losses
# touches no other input: for a stage start in the det -1 component at epsilon = 1e-3
# (stage 3), the loss is declared nonfinite, a named numerical failure of that stage.
struct Poisoned <: AbstractMatrix{Float64}
    data::Matrix{Float64}
end
Base.size(P::Poisoned) = size(P.data)
Base.getindex(P::Poisoned, i::Int, j::Int) = P.data[i, j]
Base.copy(P::Poisoned) = Poisoned(copy(P.data))    # the fit copies its input; keep the type
function SchurMOReplication.__endpoint_losses(o::SmoothedEntryL1Objective{Poisoned}, T, Q)
    losses = SchurMOReplication.__smoothed_entry_l1_losses(T, o.epsilon)
    return o.epsilon == 1e-3 && det(Q) < 0 ? merge(losses, (total = NaN,)) : losses
end

@testset "fit_entry_l1 epsilon continuation: stages, warm starts, exact-L1 selection" begin
    rng = Xoshiro(20261225)
    A = randn(rng, 3, 3)
    starts = [haar(rng, 3), haar(rng, 3; sign = -1)]
    solver = SolverOptions(max_iterations = 5, coefficient = Manopt.SteepestDescentCoefficient())
    fit = fit_entry_l1(A; starts, solver, smoothing = :epsilon_continuation)
    @test fit.status == :ok && fit.smoothing == :epsilon_continuation && fit.nonsmooth
    @test fit.subgradient_convention == :none && fit.certification == fill(:stopped_uncertified, 2)
    # Independent smoothed gradient, for the stage-epsilon check of the recorded norms.
    sgrad(Q, e) = (T = Q' * A * Q; S = T ./ sqrt.(T .^ 2 .+ e^2); A * Q * S' + A' * Q * S)
    for (k, history) in enumerate(fit.stages)
        @test [r.losses.epsilon for r in history] == [1e-1, 1e-2, 1e-3, 1e-4, 1e-5]
        @test all(r -> r.valid && r.index == k && r.iterations == 5, history) && fit.restarts[k] === last(history)
        @test isequal(history[1].start, starts[k]) && all(s -> isequal(history[s].start, history[s - 1].Q), 2:5)
        for r in history
            @test isapprox(r.gradient_norm, norm(skew_part(r.Q, sgrad(r.Q, r.losses.epsilon))); rtol = 1e-10)
            # Each stage is a direct Manopt gradient descent with the requested line search
            # and budget (bitwise equal when checked; the tolerance allows reordering only).
            q = copy(r.start)
            Manopt.gradient_descent!(Manifolds.OrthogonalMatrices(3),
                SchurMOReplication.__embedded_objective(SmoothedEntryL1Objective(A, r.losses.epsilon), q), q;
                stepsize = Manopt.ArmijoLinesearch(; retraction_method = Manifolds.QRRetraction()),
                retraction_method = Manifolds.QRRetraction(),
                stopping_criterion = Manopt.StopAfterIteration(5) | Manopt.StopWhenGradientNormLess(1e-8) |
                                     Manopt.StopWhenStepsizeLess(1e-10))
            @test isapprox(q, r.Q; atol = 1e-12)
        end
    end
    @test fit.selected == argmin([r.losses.entry_l1 for r in fit.restarts])
    # Exact L1 and L_eps rank these two restarts differently: selection must use exact L1.
    c, s = cos(pi / 8), sin(pi / 8)
    two = fit_entry_l1(1e-5 * [3.0 4; 4 0]; starts = [Matrix(1.0I, 2, 2), [c -s; s c]],
        solver = SolverOptions(max_iterations = 1, coefficient = Manopt.SteepestDescentCoefficient()),
        smoothing = :epsilon_continuation)
    @test two.selected == 1 == argmin([r.losses.entry_l1 for r in two.restarts]) &&
          argmin([r.losses.total for r in two.restarts]) == 2
    # smoothing is required and named; the first invalid stage ends and invalidates a restart.
    @test_throws UndefKeywordError fit_entry_l1(A; starts, solver)
    @test_throws ArgumentError fit_entry_l1(A; starts, solver, smoothing = :epsilon)
    failed = fit_entry_l1(fill(1e308, 3, 3); starts = starts[1:1], solver, smoothing = :epsilon_continuation)
    @test failed.status == :all_failed && length(only(failed.stages)) == 1
    @test failed.certification == [:numerical_failure]
    # A later-stage failure, deterministic: the det -1 restart is declared nonfinite at
    # its stage-3 start (Poisoned, above). If the loop went on, stages 4 and 5 would run
    # and the restart would end valid.
    late = fit_entry_l1(Poisoned(A); starts, solver, smoothing = :epsilon_continuation)
    @test length.(late.stages) == [5, 3] && [r.valid for r in late.restarts] == [true, false]
    @test late.restarts[2].stop == [:nonfinite_initial_cost] && late.selected == 1
    @test late.certification == [:stopped_uncertified, :numerical_failure]
end
