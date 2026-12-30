# PyManopt 2.2.1 ports: CG with the adaptive line
# search and the identity transport of the skew factor follows PyManopt's trajectory from the
# same starts (test/fixtures/pymanopt_cg_n10.toml, written by
# test/fixtures/pymanopt_cg_fixture.py): the loss after 29 line searches, before
# roundoff dominates, and the endpoint loss agree to 1e-10 relative, and the iteration counts
# nearly agree. A second solve on the same start gives the same endpoint bitwise (no
# line-search state carried between solves). An exactly stationary start stays a valid
# restart at the start, as PyManopt's initial gradient test returns it.
using Test
using SchurMOReplication
using TOML
using LinearAlgebra: I
import Manifolds
import ManifoldsBase
import Manopt
using Random: Xoshiro

@testset "PyManopt 2.2.1 CG trajectory and endpoints from the same starts" begin
    fixture = TOML.parsefile(joinpath(@__DIR__, "fixtures", "pymanopt_cg_n10.toml"))
    matrix(rows) = Matrix{Float64}(permutedims(reduce(hcat, rows)))
    n, k = fixture["n"], fixture["k"]
    A = matrix(fixture["A"])
    mask = [((i <= k) != (j <= k)) ? 1.0 : 0.0 for i in 1:n, j in 1:n]
    starts = [matrix(r["start"]) for r in fixture["restart"]]
    t = LieIdentityTransport()
    profile(cap) = SolverOptions(max_iterations = cap, gradient_tol = 1e-8, min_stepsize = 1e-10,
        stepsize = PyManoptAdaptiveLinesearch(; retraction_method = Manifolds.QRRetraction()),
        vector_transport_method = t, coefficient = Manopt.HestenesStiefelCoefficient(; vector_transport_method = t))
    solver, lambda = profile(50_000), fixture["lambda"]
    fit = fit_motif(A, mask; lambda, starts, solver)
    again = fit_motif(A, mask; lambda, starts, solver)
    # PyManopt's cap N allows N - 1 line searches: it counts the start as iteration 1.
    capped = fit_motif(A, mask; lambda, starts, solver = profile(fixture["capped_max_iterations"] - 1))
    for (r, expected) in enumerate(fixture["restart"])
        rec = fit.restarts[r]
        @test isapprox(capped.restarts[r].losses.total, expected["capped_loss"]; rtol = 1e-10)
        @test rec.valid && isapprox(rec.losses.total, expected["final_loss"]; rtol = 1e-10)
        # Ours count line searches, PyManopt's also the start; the last steps are dominated by
        # roundoff, so the counts agree only to within a few.
        # Roundoff-dominated last steps move the stop by a few iterations between BLAS
        # builds (88 vs 86 on start 3 locally); the capped loss above pins the trajectory.
        @test abs(rec.iterations - expected["iterations"]) <= 5
        @test again.restarts[r].Q == rec.Q && again.restarts[r].iterations == rec.iterations
    end
    # Zero gradient at the identity: diag(1, 2) under an off-diagonal mask (a zero direction).
    stationary = only(fit_motif([1.0 0.0; 0.0 2.0], [0.0 1.0; 1.0 0.0]; lambda = 0.0,
        starts = [Matrix(1.0I, 2, 2)], solver).restarts)
    @test stationary.valid && stationary.Q == Matrix(1.0I, 2, 2) && stationary.losses.total == 0
end

@testset "buffered QR retraction and stored products are exact" begin
    # The speed path must return the same bits as Manifolds' QR retraction and as
    # recomputed forward products, including when the output overwrites the input.
    rng = Xoshiro(20261230)
    for (Mf, n) in ((Manifolds.Rotations, 7), (Manifolds.OrthogonalMatrices, 40))
        M = Mf(n)
        p = Matrix(rand(rng, M)); X = Manifolds.project(M, p, randn(rng, n, n)); t = 0.37
        expected = ManifoldsBase.retract_fused(M, p, X, t, Manifolds.QRRetraction())
        r = SchurMOReplication.BufferedQRRetraction(n)
        q = similar(p)
        @test isequal(ManifoldsBase.retract_fused!(M, q, p, X, t, r), expected)
        @test isequal(ManifoldsBase.retract_fused!(M, q, p, X, t, r), expected) && r.reused == 1
        aliased = copy(p)   # the CG step writes the new point over its iterate
        @test isequal(ManifoldsBase.retract_fused!(M, aliased, aliased, X, t,
            SchurMOReplication.BufferedQRRetraction(n)), expected)
        A = randn(rng, n, n); ws = SchurMOReplication.MotifWorkspace(p)
        SchurMOReplication.__similarity!(ws, A, p); SchurMOReplication.__similarity!(ws, A, copy(p))
        @test isequal(ws.T, p' * (A * p)) && isequal(ws.AQ, A * p)
        A[1, 1] += 1   # same array, new contents: recomputed
        SchurMOReplication.__similarity!(ws, A, p)
        @test isequal(ws.T, p' * (A * p))
    end
end

@testset "gradient conversions: PyManopt's skew(Q'G) and Manifolds' projection" begin
    # Equal for orthogonal Q up to roundoff; both drive the same short fit to the same basis
    # up to roundoff.
    rng = Xoshiro(20261230)
    n = 12
    Q = Matrix(rand(rng, Manifolds.Rotations(n))); G = randn(rng, n, n)
    conv(c) = SchurMOReplication.__riemannian_gradient(c, Manifolds.Rotations(n), Q, G)
    @test isapprox(conv(:pymanopt), conv(:manifolds); rtol = 1e-13)
    A = randn(rng, n, n); start = [Matrix(rand(rng, Manifolds.Rotations(n)))]
    fit(c) = only(fit_motif(A, chain_mask(n); lambda = 0.5, starts = start,
        solver = SolverOptions(max_iterations = 20, gradient_conversion = c)).restarts)
    a, b = fit(:pymanopt), fit(:manifolds)
    @test a.iterations == b.iterations && isapprox(a.Q, b.Q; rtol = 1e-10)
    @test_throws ArgumentError SolverOptions(gradient_conversion = :exact)
end
