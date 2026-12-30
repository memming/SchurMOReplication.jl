using SchurMOReplication
using Test
using LinearAlgebra
using Random
using Manifolds
using Manopt

# Skew direction and geodesic-type path Q(t) = Q exp(tX) on SO(n).
random_skew(rng, n) = (S = randn(rng, n, n); (S - S') / 2)
random_rotation(rng, n) = rand(rng, Rotations(n))

# Central-difference step sweep of a scalar path f(t) against an exact
# derivative. Errors are relative to the natural size `scale` of the
# derivative (|<G, D>| <= |G| |D|), so tiny and large inputs are judged alike.
# The truncation error falls ~h^2 until roundoff; require a small best error
# and that trend between h = 1e-2 and 1e-3 unless already at roundoff.
function check_directional(f, exact, scale)
    steps = 10.0 .^ (-1:-1:-7)
    errs = [abs((f(h) - f(-h)) / (2h) - exact) / scale for h in steps]
    @test minimum(errs) < 1e-8
    @test errs[2] < 1e-10 || errs[2] / errs[3] > 30
end

loss_along(A, M, lambda, Q, X) = t -> motif_losses(A, M, lambda, Q * exp(t * X)).total
check_directional(A, M, lambda, Q, X, exact) = check_directional(
    loss_along(A, M, lambda, Q, X), exact, norm(motif_egrad(A, M, lambda, Q)) * norm(Q * X))

problem_matrices(rng, n) = (
    random = randn(rng, n, n),
    # strongly nonnormal: chain with large feedforward couplings
    nonnormal = (Q = random_rotation(rng, n); Q * (Diagonal(randn(rng, n)) + 50 * diagm(-1 => ones(n - 1))) * Q'),
    # nearly repeated real eigenvalues
    near_repeat = (Q = random_rotation(rng, n); Q * (Diagonal(1 .+ 1e-8 * (1:n)) + diagm(-1 => ones(n - 1))) * Q'),
    tiny = 1e-3 * randn(rng, n, n),
    large = 1e3 * randn(rng, n, n),
)

@testset "ambient gradient: directional step sweep" begin
    rng = Xoshiro(20261106)
    n = 6
    for (name, A) in pairs(problem_matrices(rng, n))
        for (M, lambda) in ((chain_mask(n), 0.5), (rand(rng, n, n), 0.3), (band_mask(n, 2), 1.0))
            Q = random_rotation(rng, n)
            X = random_skew(rng, n)
            G = motif_egrad(A, M, lambda, Q)
            exact = dot(G, Q * X)  # dQ/dt = Q X along Q exp(tX)
            @testset "$name lambda=$lambda tangent" begin
                check_directional(A, M, lambda, Q, X, exact)
            end
            # The public gradient is ambient: also check a direction H that is
            # not tangent to SO(n), along the straight path Q + tH.
            H = randn(rng, n, n)
            @testset "$name lambda=$lambda ambient" begin
                check_directional(t -> motif_losses(A, M, lambda, Q + t * H).total,
                    dot(G, H), norm(G) * norm(H))
            end
            # H is not tangent: Q'H has a nonzero symmetric (normal) part.
            @test norm(Q' * H + H' * Q) > 0.1
        end
    end
end

@testset "Manopt adapter at a nonidentity basis" begin
    rng = Xoshiro(20261106)
    n = 5
    A = randn(rng, n, n)
    M = chain_mask(n)
    lambda = 0.5
    Rot = Rotations(n)
    Q = random_rotation(rng, n)
    @test norm(Q - I) > 0.5
    emo = SchurMOReplication.__embedded_objective(SchurMOReplication.MotifObjective(A, M, lambda), Q)
    R = Manopt.get_gradient(Rot, emo, Q)
    # Lie-algebra representation: skew, and embed gives Q * R.
    @test norm(R + R') < 1e-12 * max(1, norm(R))
    @test isapprox(embed(Rot, Q, R), Q * R)
    for _ in 1:3
        X = random_skew(rng, n)
        lhs = inner(Rot, Q, R, X)
        # metric identity: <grad, X>_Q = <egrad, embed(Q, X)>_F
        @test isapprox(lhs, dot(motif_egrad(A, M, lambda, Q), embed(Rot, Q, X)); rtol = 1e-12)
        check_directional(A, M, lambda, Q, X, lhs)
    end
    @test isapprox(Manopt.get_cost(Rot, emo, Q), motif_losses(A, M, lambda, Q).total; rtol = 1e-14)
end

@testset "stale workspace: callbacks depend only on their input basis" begin
    rng = Xoshiro(20261106)
    n = 5
    A = randn(rng, n, n)
    M = chain_mask(n)
    Rot = Rotations(n)
    Q1 = random_rotation(rng, n)
    Q2 = random_rotation(rng, n)
    emo = SchurMOReplication.__embedded_objective(SchurMOReplication.MotifObjective(A, M, 0.5), Q1)
    c1 = Manopt.get_cost(Rot, emo, Q1)
    R2 = Manopt.get_gradient(Rot, emo, Q2)      # gradient at a different basis
    c2 = Manopt.get_cost(Rot, emo, Q2)
    R1 = Manopt.get_gradient(Rot, emo, Q1)
    fresh = SchurMOReplication.__embedded_objective(SchurMOReplication.MotifObjective(A, M, 0.5), Q1)
    @test isapprox(R2, Manopt.get_gradient(Rot, fresh, Q2); rtol = 1e-14)
    @test isapprox(R1, Manopt.get_gradient(Rot, fresh, Q1); rtol = 1e-14)
    @test isapprox(c1, motif_losses(A, M, 0.5, Q1).total; rtol = 1e-14)
    @test isapprox(c2, motif_losses(A, M, 0.5, Q2).total; rtol = 1e-14)
    # Inputs are not mutated by evaluation.
    Q2copy = copy(Q2)
    Manopt.get_gradient(Rot, emo, Q2)
    @test Q2 == Q2copy
end

@testset "Float32 kernels track Float64" begin
    rng = Xoshiro(20261106)
    n = 6
    A = randn(rng, n, n)
    M = chain_mask(n)
    Q = random_rotation(rng, n)
    L64 = motif_losses(A, M, 0.5, Q)
    L32 = motif_losses(Float32.(A), Float32.(M), 0.5f0, Float32.(Q))
    @test L32.total isa Float32
    @test isapprox(L32.total, L64.total; rtol = 1e-5)
    G64 = motif_egrad(A, M, 0.5, Q)
    G32 = motif_egrad(Float32.(A), Float32.(M), 0.5f0, Float32.(Q))
    @test eltype(G32) == Float32
    @test isapprox(G32, G64; rtol = 1e-4)
end

@testset "large integer mask weights are squared in floating point" begin
    rng = Xoshiro(20261106)
    n = 4
    A = randn(rng, n, n)
    Q = random_rotation(rng, n)
    Mint = [i > j + 1 ? 10^10 : 0 for i in 1:n, j in 1:n]   # 10^20 overflows Int64
    Mfloat = Float64.(Mint)
    @test isapprox(motif_losses(A, Mint, 0.5, Q).total, motif_losses(A, Mfloat, 0.5, Q).total;
        rtol = 1e-14)
    G = motif_egrad(A, Mint, 0.5, Q)
    @test all(isfinite, G)
    @test isapprox(G, motif_egrad(A, Mfloat, 0.5, Q); rtol = 1e-14)
    H = randn(rng, n, n)
    check_directional(t -> motif_losses(A, Mfloat, 0.5, Q + t * H).total, dot(G, H),
        norm(G) * norm(H))
end

# Function barriers so @allocated measures only the kernel call.
cost_allocations(ws, A, M, Q) = @allocated SchurMOReplication.__motif_cost!(ws, A, M, 0.4, Q)
gradient_allocations(G, ws, A, M, Q) = @allocated SchurMOReplication.__motif_egrad!(G, ws, A, M, 0.4, Q)

@testset "workspace kernels: match allocating forms and allocate nothing" begin
    rng = Xoshiro(20261106)
    n = 8
    A = randn(rng, n, n)
    M = rand(rng, n, n)
    Q = random_rotation(rng, n)
    ws = SchurMOReplication.MotifWorkspace(Q)
    G = zeros(n, n)
    c = SchurMOReplication.__motif_cost!(ws, A, M, 0.4, Q)
    SchurMOReplication.__motif_egrad!(G, ws, A, M, 0.4, Q)
    @test isapprox(c, motif_losses(A, M, 0.4, Q).total; rtol = 1e-14)
    @test isapprox(G, motif_egrad(A, M, 0.4, Q); rtol = 1e-13)
    cost_allocations(ws, A, M, Q)            # compile before measuring
    gradient_allocations(G, ws, A, M, Q)
    @test cost_allocations(ws, A, M, Q) == 0
    @test gradient_allocations(G, ws, A, M, Q) == 0
end

@testset "gradient_tol = 0 keeps an exactly stationary start valid" begin
    A, Q = [1.0 0; 0 2], [1.0 0; 0 1]
    for cap in (1, 2, 10)
        fit = fit_motif(A, chain_mask(2); lambda = 0.5, starts = [Q],
            solver = SolverOptions(gradient_tol = 0.0, max_iterations = cap))
        r = only(fit.restarts)
        @test fit.status == :ok && r.valid && r.losses.total == 0 && r.Q == Q
        @test r.iterations == 0 && r.stop == [:gradient_tol]
    end
    # A nonidentity basis, which even a zero step would move by roundoff.
    H = [1 1; 1 -1]
    Q4 = kron(H, H) / 2
    A4 = Q4[:, 1] * Q4[:, 2]'
    for cap in (1, 2)
        fit = fit_motif(A4, chain_mask(4); lambda = 0.5, starts = [Q4],
            solver = SolverOptions(gradient_tol = 0.0, max_iterations = cap))
        r = only(fit.restarts)
        @test fit.status == :ok && r.valid && r.losses.total == 0.5 && r.gradient_norm == 0
        @test r.Q == Q4 && r.Q !== r.start && r.iterations == 0 && r.stop == [:gradient_tol]
    end
    # A nonzero gradient never meets a zero tolerance.
    r = only(fit_motif([1.0 3; 0 2], chain_mask(2); lambda = 0.5, starts = [Q],
        solver = SolverOptions(gradient_tol = 0.0, max_iterations = 1)).restarts)
    @test r.gradient_norm > 0 && r.stop == [:iteration_cap]
end
