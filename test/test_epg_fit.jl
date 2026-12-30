using SchurMOReplication
using SchurMOReplication: EPGEndpoint, EPGObjective
using Test
using LinearAlgebra
using Random

# Weights of Table F1 of arXiv:2612.02840v1.
const LNEG, LSPARSE = 1 // 4, 3 // 4
const K12 = [0 1; -1 0]

# Q * exp(theta * K) for the Givens generator on columns (i, j).
function givens_curve(Q, i, j, theta)
    G = Matrix{Float64}(I, size(Q)...)
    c, s = cos(theta), sin(theta)
    G[i, i], G[i, j], G[j, i], G[j, j] = c, s, -s, c
    return Q * G
end
total(A, M, Q) = epg_losses(A, M, Float64(LNEG), Float64(LSPARSE), Q).total
# One-sided slopes along +K (Dplus) and along -K (Dminus), by forward differences.
function one_sided(A, M, Q, i, j; h = 1e-7)
    f0 = total(A, M, Q)
    return ((total(A, M, givens_curve(Q, i, j, h)) - f0) / h,
            (total(A, M, givens_curve(Q, i, j, -h)) - f0) / h)
end

cost_allocations(ws, A, M, Q) = @allocated SchurMOReplication.__epg_cost!(ws, A, M, 0.25, 0.75, Q)
gradient_allocations(G, ws, A, M, Q) = @allocated SchurMOReplication.__epg_egrad!(G, ws, A, M, 0.25, 0.75, Q)

@testset "EPG objective: exact fixtures" begin
    M2 = [0 1; 1 0]
    Z2 = zeros(Rational{Int}, 2, 2)
    I2 = Rational{Int}[1 0; 0 1]
    R = Rational{Int}[3 -4; 4 3] // 5
    A3 = Rational{Int}[0 1//2; 0 1]
    @test epg_losses(Z2, M2, LNEG, LSPARSE, I2).total == 3 // 2
    @test epg_losses(Z2, M2, LNEG, LSPARSE, R).total == 21 // 10
    l3 = epg_losses(A3, M2, LNEG, LSPARSE, I2)
    @test (l3.band, l3.negative, l3.sparsity, l3.total) == (1 // 4, 0, 2, 7 // 4)
    # One-sided Givens slopes along +K12 and -K12.
    for (A, Q, plus, minus) in ((Z2, I2, 1.5, 1.5), (Z2, R, 0.3, -0.3), (A3, I2, 0.5, 2.5))
        dp, dm = one_sided(Float64.(A), Float64.(M2), Float64.(Q), 1, 2)
        @test isapprox(dp, plus; atol = 1e-5) && isapprox(dm, minus; atol = 1e-5)
    end
    # The chosen subgradient (sign(0) = 0) gives slope -1 along +K12 at the third
    # fixture, although the one-sided derivative there is +0.5.
    G3 = epg_egrad(Float64.(A3), Float64.(M2), 0.25, 0.75, Matrix(1.0I, 2, 2))
    @test isapprox(dot(G3, K12), -1; atol = 1e-12)
    # The third fixture embedded at indices 1 and 6 of n = 10 with beta = 4.
    M10 = circular_band_mask(10, 4)
    A10 = zeros(10, 10); A10[1, 6] = 0.5; A10[6, 6] = 1.0
    Q10 = Matrix(1.0I, 10, 10)
    @test total(A10, M10, Q10) == 7.75
    dp, dm = one_sided(A10, M10, Q10, 1, 6)
    @test isapprox(dp, 0.5; atol = 1e-5) && isapprox(dm, 2.5; atol = 1e-5)
end

@testset "EPG objective: masks, validation, gradient, kernels" begin
    M = circular_band_mask(10, 4)
    @test M == M' && count(==(1.0), M) == 10
    @test all(M[i, j] == (abs(i - j) == 5) for i in 1:10, j in 1:10)
    @test count(==(1.0), circular_band_mask(46, 4)) == 46 * (46 - 9)
    for (n, beta) in ((10, 5), (10, -1), (9, 4))
        @test_throws ArgumentError circular_band_mask(n, beta)
    end
    A = randn(Xoshiro(20261106), 6, 6)
    M6 = circular_band_mask(6, 1)
    @test !SchurMOReplication.__nonsmooth(EPGObjective(A, M6, 0.25, 0))
    @test SchurMOReplication.__nonsmooth(EPGObjective(A, M6, 0, 0.75))
    for args in ((A, M6, -0.25, 0.75), (A, M6, 0.25, NaN), (A, -M6, 0.25, 0.75),
            (A[:, 1:5], M6, 0.25, 0.75), (A, M6[1:5, 1:5], 0.25, 0.75), (A, M6, 0.25, Inf))
        @test_throws ArgumentError EPGObjective(args...)
    end
    # Gradient against a central difference along a random tangent direction, at a
    # basis without zero entries (where the objective is differentiable).
    rng = Xoshiro(20261106)
    Q = Matrix(qr(randn(rng, 6, 6)).Q)
    @test minimum(abs, Q) > 1e-3
    Omega = (W = randn(rng, 6, 6); W - W')
    G = epg_egrad(A, M6, 0.25, 0.75, Q)
    h = 1e-6
    fd = (epg_losses(A, M6, 0.25, 0.75, Q * exp(h * Omega)).total -
          epg_losses(A, M6, 0.25, 0.75, Q * exp(-h * Omega)).total) / (2h)
    @test isapprox(dot(G, Q * Omega), fd; rtol = 1e-6)
    # The public gradient is ambient: check it along a general, non-tangent direction.
    Dn = randn(rng, 6, 6)
    fd_ambient = (epg_losses(A, M6, 0.25, 0.75, Q + h * Dn).total -
                  epg_losses(A, M6, 0.25, 0.75, Q - h * Dn).total) / (2h)
    @test isapprox(dot(G, Dn), fd_ambient; rtol = 1e-6)
    @test abs(dot(G, Dn) - dot(G, Q * Omega)) > 1e-3
    # In-place kernels agree with the allocating ones and do not allocate.
    ws = SchurMOReplication.MotifWorkspace(Q)
    Gw = similar(Q)
    @test SchurMOReplication.__epg_cost!(ws, A, M6, 0.25, 0.75, Q) == epg_losses(A, M6, 0.25, 0.75, Q).total
    @test SchurMOReplication.__epg_egrad!(Gw, ws, A, M6, 0.25, 0.75, Q) == G
    @test ws.cost_evaluations[] == 1 && ws.gradient_evaluations[] == 1
    cost_allocations(ws, A, M6, Q); gradient_allocations(Gw, ws, A, M6, Q)
    @test cost_allocations(ws, A, M6, Q) == 0
    @test gradient_allocations(Gw, ws, A, M6, Q) == 0
end

haar(rng, n) = (Q = Matrix(qr(randn(rng, n, n)).Q); det(Q) < 0 && (Q[:, 1] .*= -1); Q)

@testset "fit_epg: rounding, selection, certification, controls" begin
    rng = Xoshiro(20261106)
    n = 8
    ring = [min(abs(i - j), n - abs(i - j)) <= 1 && i != j ? 1.0 : 0.0 for i in 1:n, j in 1:n]
    q = randperm(rng, n)
    A = ring[q, q]
    M = circular_band_mask(n, 1)
    starts = [haar(rng, n) for _ in 1:3]
    before = copy(Random.default_rng())
    solver = SolverOptions(max_iterations = 300)
    fit = fit_epg(A, M; lambda_neg = 0.25, lambda_sparse = 0.75, starts, solver)
    @test copy(Random.default_rng()) == before
    @test fit.status == :ok && fit.nonsmooth && fit.subgradient_convention == :sign_zero_is_zero
    @test length(fit.restarts) == length(fit.endpoints) == 3
    @test all(r -> keys(r.losses) == (:band, :negative, :sparsity, :total), fit.restarts)
    @test all(e -> e.certification == :stopped_uncertified, fit.endpoints)
    for (r, e) in zip(fit.restarts, fit.endpoints)
        @test e.valid == r.valid
        if e.valid
            @test isperm(e.permutation) && e.permutation == greedy_permutation(r.Q)
            p = e.permutation
            @test e.rounded_offband == sum((M[i, j] * A[p, p][i, j])^2 for i in 1:n, j in 1:n)
        end
    end
    eligible = [k for (k, e) in enumerate(fit.endpoints) if e.eligible]
    @test fit.selected == eligible[argmin([fit.endpoints[k].rounded_offband for k in eligible])]
    @test selected_restart(fit) === fit.restarts[fit.selected]
    @test starts[1] == fit.restarts[1].start && starts[1] !== fit.restarts[1].start

    # Smooth control: no sparsity term.
    smooth = fit_epg(A, M; lambda_neg = 0.25, lambda_sparse = 0, starts = starts[1:1], solver)
    @test !smooth.nonsmooth && smooth.endpoints[1].certification == :smooth_stop
    # Zero-A control: the sparsity term still drives the fit (no zero-matrix shortcut).
    zeroA = fit_epg(zeros(4, 4), circular_band_mask(4, 1); lambda_neg = 0.25,
        lambda_sparse = 0.75, starts = [haar(rng, 4)], solver)
    r0 = zeroA.restarts[1]
    @test r0.valid && r0.losses.band == 0 && r0.losses.negative == 0
    @test r0.losses.sparsity < sum(abs, r0.start)
    # All restarts fail: overflow at the start.
    failed = fit_epg(fill(1e200, 4, 4), circular_band_mask(4, 1); lambda_neg = 0.25,
        lambda_sparse = 0.75, starts = [haar(rng, 4)], solver)
    @test failed.status == :all_failed && failed.selected === nothing
    @test selected_restart(failed) === nothing
    @test failed.endpoints[1].certification == :numerical_failure && !failed.endpoints[1].eligible
    @test failed.endpoints[1].permutation === nothing && isnan(failed.endpoints[1].rounded_offband)
    # Invalid start throws before any solve.
    bad = haar(rng, n); bad[:, 1] .*= -1
    @test_throws ArgumentError fit_epg(A, M; lambda_neg = 0.25, lambda_sparse = 0.75,
        starts = [bad], solver)
    # Selection ties go to the lower index; ineligible endpoints never win.
    e(value, eligible) = EPGEndpoint(:stopped_uncertified, eligible, eligible ? [1] : nothing,
        value, isfinite(value), eligible && isfinite(value))
    @test select_lowest_rounded_loss([e(2.0, true), e(1.0, true), e(1.0, true), e(0.5, false)]) == 2
    @test select_lowest_rounded_loss([e(NaN, false)]) === nothing
end

@testset "fit_epg: integer A and integer or Bool mask round in Float64" begin
    # (1 * 4e9)^2 = 1.6e19 exceeds typemax(Int64); at the identity start the
    # projected gradient is zero, so the endpoint is valid and must be rounded
    # with the same Float64 arithmetic as the fitted objective.
    A = Int64[0 4_000_000_000; 0 0]
    for M in (Int64[0 1; 1 0], Bool[0 1; 1 0])
        fit = fit_epg(A, M; lambda_neg = 0.25, lambda_sparse = 0.75,
            starts = [Matrix(1.0I, 2, 2)], solver = SolverOptions(max_iterations = 10))
        record, endpoint = fit.restarts[1], fit.endpoints[1]
        @test record.valid && record.losses.band == 1.6e19
        @test endpoint.eligible && endpoint.permutation == [1, 2]
        @test endpoint.rounded_offband == 1.6e19
        @test fit.status == :ok && fit.selected == 1
    end
end

@testset "fits own their inputs: overwriting the caller's arrays changes nothing" begin
    solver = SolverOptions(max_iterations = 5)
    A0, M0 = [0.0 0.5; 1 0.25], [0.0 0; 1 0]
    starts = [[1.0 0; 0 1], [0.6 -0.8; 0.8 0.6]]
    fits = (
        ((A, M) -> fit_motif(A, M; lambda = 0.5, starts, solver),
            (o, Q) -> motif_losses(o.A, o.mask, o.lambda, Q)),
        ((A, M) -> fit_epg(A, M; lambda_neg = 0.25, lambda_sparse = 0.75, starts, solver),
            (o, Q) -> epg_losses(o.A, o.mask, o.lambda_neg, o.lambda_sparse, Q)),
        ((A, M) -> fit_entry_l1(A; starts, solver, smoothing = :none),
            (o, Q) -> entry_l1_losses(o.A, Q)),
        ((A, M) -> fit_entry_l1(A; starts, solver, smoothing = :epsilon_continuation),
            (o, Q) -> entry_l1_losses(o.A, Q)))
    for (fit, replay) in fits
        A, M = copy(A0), copy(M0)
        result = fit(A, M)
        A .= 7
        M .= 0
        o = result.objective
        @test o.A == A0
        hasproperty(o, :mask) && @test o.mask == M0
        for r in result.restarts
            @test r.T == r.Q' * (o.A * r.Q)
            now = replay(o, r.Q)
            @test all(k -> now[k] == r.losses[k], filter(!=(:total), keys(now)))
        end
    end
end
