using SchurMOReplication
using Test
using LinearAlgebra
using Manifolds

include("five_by_five_fixtures.jl")
include("structure_helpers.jl")

# Independent exact objective from the explicit index rules (Sec. 3.2 of
# arXiv:2612.02840v1, lower convention), using no package code. `weight(i, j)` is the
# mask entry.
function exact_objective(T, weight, lambda)
    n = size(T, 1)
    schur = zero(eltype(T))
    motif = zero(eltype(T))
    for j in 1:n, i in 1:n
        if i < j
            schur += T[i, j]^2
        end
        motif += weight(i, j)^2 * T[i, j]^2
    end
    return (schur = schur, motif = motif, total = lambda * schur + (1 - lambda) * motif)
end

band_weight(beta) = (i, j) -> i > j + beta ? 1 : 0
matrix_weight(M) = (i, j) -> M[i, j]
transformed(A, Q) = Q' * A * Q

# ---------------------------------------------------------------------------
# Exact certificates (rational arithmetic), separate from solver behavior.
# ---------------------------------------------------------------------------

@testset "known basis Q5 and predeclared starts" begin
    H = (2 // 5) * ones(Rational{Int}, 5, 5) - I
    P = Matrix{Rational{Int}}(I, 5, 5)[:, [2, 3, 4, 5, 1]]
    @test Q5 == H * P
    @test Q5' * Q5 == I
    @test det(Q5) == 1
    @test Q5 != Q5'                       # nonsymmetric: transpose errors are visible
    @test GIVENS_C^2 + GIVENS_S^2 == 1
    for S in RECOVERY_STARTS
        @test S' * S == I
        @test det(S) == 1
        @test S != Q5                     # the known solution is not a recovery start
    end
end

@testset "exact certificates: chain, band, weighted" begin
    for case in (CHAIN_5, BAND_5, WEIGHTED_5)
        @test transformed(case.A, Q5) == case.T
        @test sum(abs2, case.A) == case.frobenius_squared
        # Wrong-transpose negative control: Q5 * A * Q5' is not the known form.
        @test transformed(case.A, Q5') != case.T
    end
    # (1) chain: zero objective at the witness, and the package agrees exactly.
    c = CHAIN_5
    chain_mask_q = Rational{Int}.(band_mask(5, 1))
    @test exact_objective(c.T, band_weight(1), c.lambda).total == c.optimum
    @test motif_losses(c.A, chain_mask_q, c.lambda, Q5).total == c.optimum
    @test exact_objective(transformed(c.A, Q5'), band_weight(1), c.lambda).total > 0
    # (2) band: zero for beta = 2; value 3 at the same witness under beta = 1.
    b = BAND_5
    @test exact_objective(b.T, band_weight(2), b.lambda).total == b.optimum
    @test motif_losses(b.A, Rational{Int}.(band_mask(5, 2)), b.lambda, Q5).total == b.optimum
    @test exact_objective(b.T, band_weight(1), b.lambda).total == b.chain_value_at_witness
    # (3) weighted: motif term is 4 * norm(A)^2 = 40 on orthogonal bases, so 20 is
    # the global minimum; it is attained at the eigenbasis witness.
    w = WEIGHTED_5
    @test 4 * w.frobenius_squared == w.motif_constant
    @test exact_objective(w.T, matrix_weight(w.mask), w.lambda).total == w.optimum
    for S in (Q5, RECOVERY_STARTS...)
        @test exact_objective(transformed(w.A, S), matrix_weight(w.mask), w.lambda).motif ==
              w.motif_constant
    end
end

@testset "predeclared starts are not solutions (exact)" begin
    for (case, weight) in ((CHAIN_5, band_weight(1)), (BAND_5, band_weight(2)),
            (WEIGHTED_5, matrix_weight(WEIGHTED_5.mask)))
        for S in RECOVERY_STARTS
            @test exact_objective(transformed(case.A, S), weight, case.lambda).total >
                  case.optimum
        end
    end
end

@testset "nilpotent Jordan chain J5" begin
    J = NILPOTENT_5.T
    @test J^4 != zeros(Rational{Int}, 5, 5) && J^5 == zeros(Rational{Int}, 5, 5)
    @test NILPOTENT_5.A == J                       # integer J5, witness I
    @test exact_objective(J, band_weight(1), NILPOTENT_5.lambda).total == 0
    @test transformed(NILPOTENT_5.A_hidden, Q5) == J   # hidden variant, certificate only
    @test sum(abs2, NILPOTENT_5.A_hidden) == NILPOTENT_5.frobenius_squared
    # The witness is a converged zero-loss endpoint (no recovery claimed).
    fit = fit_motif(Float64.(NILPOTENT_5.A), chain_mask(5); lambda = 0.5,
        starts = [Matrix{Float64}(I, 5, 5)])
    r = fit.restarts[1]
    @test r.valid && :gradient_tol in r.stop && r.losses.total == 0
    # Schur reconstruction only; defective spectra are not compared numerically.
    for A in (Float64.(NILPOTENT_5.A), Float64.(NILPOTENT_5.A_hidden))
        Qb, Tb = lower_schur(A)
        @test norm(Qb' * Qb - I) < 100 * 5 * eps()
        @test norm(Qb * Tb * Qb' - A) < 100 * 5 * eps() * max(1, opnorm(A))
        @test is_lower_quasi_triangular(Tb; tol = 100 * 5 * eps() * max(1, opnorm(A)))
    end
end

@testset "complex-pair lower Schur target: certificate and baseline" begin
    c = COMPLEX_BASELINE_5
    @test transformed(c.A, Q5) == c.T
    @test transformed(c.A, Q5') != c.T
    B = c.T[1:2, 1:2]
    @test tr(B) == c.block_trace && det(B) == c.block_determinant   # 1 +- 2i
    @test diag(c.T)[3:5] == c.real_eigenvalues
    A = Float64.(c.A)
    Qb, Tb = lower_schur(A)
    tol = 100 * 5 * eps() * max(1, opnorm(A))
    @test norm(Qb * Tb * Qb' - A) < tol
    @test is_lower_quasi_triangular(Tb; tol = tol)
    # LAPACK may place the blocks anywhere: compare block invariants, not positions.
    pairs, singles = schur_blocks(Tb; tol = tol)
    @test length(pairs) == 1 && length(singles) == 3
    p = only(pairs)
    Bb = Tb[p:(p + 1), p:(p + 1)]
    @test abs(tr(Bb) - 2) <= 1e-10 && abs(det(Bb) - 5) <= 1e-10
    @test isapprox(sort(diag(Tb)[singles]), Float64.(c.real_eigenvalues); atol = 1e-10)
end

@testset "weighted case: the Riemannian gradient ignores the constant motif term" begin
    w = WEIGHTED_5
    A = Float64.(w.A)
    M = Float64.(w.mask)
    for S in RECOVERY_STARTS
        Sf = Float64.(S)
        G = motif_egrad(A, M, 0.0, Sf)      # lambda = 0: the motif term alone
        @test norm(G) > 1                  # ambient gradient is not zero
        @test norm(Manifolds.project(Rotations(5), Sf, G)) <= 1e-12 * norm(G)
    end
end

# ---------------------------------------------------------------------------
# Solver behavior from the predeclared non-solution starts (Float64).
# Acceptance (predeclared): every restart valid and |total - optimum| <= 1e-10.
# The strictly-upper energy and the mask residual are then each at most
# 2 * 1e-10 because lambda = 1/2. No fixed support or diagonal order is required:
# other orderings or signs of a solution are equally valid.
# ---------------------------------------------------------------------------

@testset "solver recovery from predeclared starts: $name" for (name, case, mask) in (
        ("chain", CHAIN_5, chain_mask(5)),
        ("band", BAND_5, band_mask(5, 2)),
        ("weighted", WEIGHTED_5, Float64.(WEIGHTED_5.mask)))
    A = Float64.(case.A)
    optimum = Float64(case.optimum)
    starts = [Float64.(S) for S in RECOVERY_STARTS]
    fit = fit_motif(A, mask; lambda = 0.5, starts = starts)
    @test fit.status == :ok
    gap = RECOVERY_OBJECTIVE_GAP
    for r in fit.restarts
        @testset "restart $(r.index)" begin
            @test r.valid
            @test abs(r.losses.total - optimum) <= gap
            @test r.losses.schur <= 2 * gap
            residual = case === WEIGHTED_5 ? abs(r.losses.motif - Float64(case.motif_constant)) :
                       r.losses.motif
            @test residual <= 2 * gap
            @test norm(r.Q * r.T * r.Q' - A) <= 100 * 5 * eps() * max(1, opnorm(A))
        end
    end
end
