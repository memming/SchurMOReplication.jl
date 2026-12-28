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
import Manopt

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
