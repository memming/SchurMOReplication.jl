# ComplexSchurPenalty (Sec. 3.2 of arXiv:2612.02840v1): required weight, literal family
# kernels, a 3x3 counterexample's one-sided slopes as expected regressions
# (not recovery targets), named edge cases, ambient finite differences away from kinks,
# workspace agreement, numerical-failure handling and the computed endpoint view.
using Test, LinearAlgebra, Random
using SchurMOReplication
import Manifolds

cp(w) = ComplexSchurPenalty(first_superdiag_weight = w)
# Direct literal evaluation of the family, independent of the kernels.
literal(T, w) = sum((T[i, j]^2 for i in axes(T, 1), j in axes(T, 2) if j > i + 1); init = 0.0) +
    w * sum((abs(T[i, i + 1]) for i in 1:(size(T, 1) - 1)); init = 0.0)

@testset "complex penalty: required finite nonnegative weight" begin
    @test_throws UndefKeywordError ComplexSchurPenalty()
    for bad in (-1.0, NaN, Inf, -Inf, true)
        @test_throws ArgumentError cp(bad)
    end
    @test_throws Exception cp(1.0 + 0im)
    @test cp(0).first_superdiag_weight === 0 && cp(2.5).first_superdiag_weight === 2.5
    @test SchurMOReplication.MotifObjective(ones(3, 3), chain_mask(3), 0.5, cp(1.0)).schur_penalty == cp(1.0)
    @test_throws ArgumentError SchurMOReplication.MotifObjective(ones(3, 3), chain_mask(3), 0.5, :complex)
end

@testset "complex penalty: literal family, edge cases and weighted masks" begin
    rng = Xoshiro(20261107)
    for n in (1, 2, 5)
        A, Q = randn(rng, n, n), Matrix(qr(randn(rng, n, n)).Q)
        M = n == 1 ? zeros(1, 1) : band_mask(n, 1) .* rand(rng, n, n)       # weighted mask
        T = Q' * A * Q
        for w in (0.0, 0.7), lambda in (0.0, 0.5)
            l, r = motif_losses(A, M, lambda, Q; schur_penalty = cp(w)), motif_losses(A, M, lambda, Q)
            @test l.motif == r.motif                                         # the motif term is shared
            @test isapprox(l.schur, literal(T, w); rtol = 1e-12, atol = 1e-15)
            @test l.total == lambda * l.schur + (1 - lambda) * l.motif
        end
    end
    @test motif_losses(ones(1, 1), zeros(1, 1), 0.5, ones(1, 1); schur_penalty = cp(3.0)).schur == 0   # n = 1
    l2 = motif_losses([1.0 -2; 3 4], zeros(2, 2), 0.5, Matrix(1.0I, 2, 2); schur_penalty = cp(2.0))
    @test l2.schur == 4.0                                                    # n = 2: w * |T[1, 2]| only
    z = motif_egrad(zeros(4, 4), chain_mask(4), 0.5, Matrix(1.0I, 4, 4); schur_penalty = cp(1.0))
    @test z == zeros(4, 4)                                                   # zero matrix: sign(0) = 0
    u = randn(rng, 4); R = u * u'                                            # rank deficient
    Qr = Matrix(qr(randn(rng, 4, 4)).Q)
    @test isapprox(motif_losses(R, chain_mask(4), 0.5, Qr; schur_penalty = cp(1.0)).schur,
        literal(Qr' * R * Qr, 1.0); rtol = 1e-12)
    @test all(isfinite, motif_egrad(R, chain_mask(4), 0.5, Qr; schur_penalty = cp(1.0)))
end

@testset "complex penalty: 3x3 counterexample (expected one-sided slopes)" begin
    r, a, b, c = 0.2, -0.5, 0.6, 1.2
    A = [r 0 0; c a -b; 0 b a]
    K = [0.0 0 1; 0 0 0; -1 0 0]
    M, lambda, p = chain_mask(3), 0.5, cp(1.0)
    L(Q) = motif_losses(A, M, lambda, Q; schur_penalty = p).total
    h = 1e-7                       # one-sided quotients; their error is O(h) with small coefficients
    @test isapprox((L(exp(h * K)) - L(I(3))) / h, -0.30; atol = 1e-5)       # forward/right
    @test isapprox((L(exp(-h * K)) - L(I(3))) / h, 0.90; atol = 1e-5)       # reverse/right
    G = motif_egrad(A, M, lambda, Matrix(1.0I, 3, 3); schur_penalty = p)
    @test isapprox(sum(G .* K), -0.60; atol = 1e-12)                         # chosen sign(0) = 0
end

@testset "complex penalty: ambient finite differences away from kinks, workspace agreement" begin
    rng = Xoshiro(20261108)
    A, Q, E = randn(rng, 5, 5), randn(rng, 5, 5), randn(rng, 5, 5)          # non-orthogonal Q, non-tangent E
    T = Q' * (A * Q)                                                         # the library's association
    @test minimum(abs(T[i, i + 1]) for i in 1:4) > 1e-2                      # away from the kinks
    M, p, h = band_mask(5, 1) .* (1 .+ 2 .* rand(rng, 5, 5)), cp(0.8), 1e-6   # nonuniform weights
    f(X) = motif_losses(A, M, 0.5, X; schur_penalty = p).total
    G = motif_egrad(A, M, 0.5, Q; schur_penalty = p)
    @test isapprox((f(Q + h * E) - f(Q - h * E)) / (2h), sum(G .* E); rtol = 1e-6)
    ws = SchurMOReplication.MotifWorkspace(Q)
    @test SchurMOReplication.__motif_cost!(ws, A, M, 0.5, Q, p) == f(Q)
    @test SchurMOReplication.__motif_egrad!(similar(Q), ws, A, M, 0.5, Q, p) == G
    # The five driver hooks carry the penalty through.
    o = SchurMOReplication.MotifObjective(A, M, 0.5, p)
    @test SchurMOReplication.__nonsmooth(o) && SchurMOReplication.__egrad(o, Q) == G
    @test SchurMOReplication.__cost!(SchurMOReplication.__workspace(o, Q), o, Q) == f(Q)
    @test SchurMOReplication.__egrad!(similar(Q), SchurMOReplication.__workspace(o, Q), o, Q) == G
    @test SchurMOReplication.__endpoint_losses(o, T, Q) == motif_losses(A, M, 0.5, Q; schur_penalty = p)
end

@testset "complex penalty: fits, numerical failure and the endpoint view" begin
    before = copy(Random.default_rng())
    r, a, b, c = 0.2, -0.5, 0.6, 1.2
    A = [r 0 0; c a -b; 0 b a]
    starts = [Matrix(1.0I, 3, 3), rand(Xoshiro(20261109), Manifolds.Rotations(3))]
    solver = SolverOptions(max_iterations = 20)
    fit = fit_motif(A, chain_mask(3); lambda = 0.5, starts, solver, schur_penalty = cp(1.0))
    @test fit.nonsmooth
    s = motif_endpoint_status(fit)
    @test length(s) == 2 && all(x -> x.penalty == :complex_schur && x.first_superdiag_weight == 1.0, s)
    @test all(x -> x.absolute_term_active && x.subgradient_convention == :sign_zero_is_zero, s)
    @test all(x -> x.gradient_norm_kind == :projected_chosen_subgradient, s)
    # Capped at 20 iterations: valid, no named failure, so the shared rule says :stopped_uncertified.
    @test all(x -> x.valid && x.stop == [:iteration_cap] && x.certification == :stopped_uncertified, s)
    @test all(k -> s[k].stop == fit.restarts[k].stop && s[k].stop !== fit.restarts[k].stop, 1:2)   # copied
    valid = [k for k in 1:2 if fit.restarts[k].valid]
    @test fit.selected == valid[argmin([fit.restarts[k].losses.total for k in valid])]
    # Inactive parameters: lambda = 0 or w = 0 is smooth, labelled :smooth_stop.
    for (lambda, w) in ((0.0, 1.0), (0.5, 0.0))
        f0 = fit_motif(A, chain_mask(3); lambda, starts = starts[1:1], solver, schur_penalty = cp(w))
        s0 = only(motif_endpoint_status(f0))
        @test !f0.nonsmooth && !s0.absolute_term_active && s0.gradient_norm_kind == :riemannian_gradient
        @test s0.certification == :smooth_stop
    end
    # Overflow takes the existing named numerical-failure path; the label is independent of validity.
    huge = copy(A); huge[3, 1] = 1e200
    ff = fit_motif(huge, chain_mask(3); lambda = 0.5, starts = starts[1:1], solver, schur_penalty = cp(1.0))
    @test ff.status == :all_failed && only(motif_endpoint_status(ff)).certification == :numerical_failure
    @test !only(motif_endpoint_status(ff)).valid
    # The real default view.
    rf = only(motif_endpoint_status(fit_motif(A, chain_mask(3); lambda = 0.5, starts = starts[1:1], solver)))
    @test rf.penalty == :real_schur && rf.first_superdiag_weight === nothing && rf.certification == :smooth_stop
    @test copy(Random.default_rng()) == before
end
