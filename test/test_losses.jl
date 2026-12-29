using SchurMOReplication
using Test
using LinearAlgebra
using Random

# Independent references: explicit loops over the definitions of Sec. 3.2 of
# arXiv:2612.02840v1 (lower convention), written without the package's mask or
# workspace code.
function reference_losses(A, M, lambda, Q)
    T = Q' * A * Q
    n = size(T, 1)
    schur = zero(eltype(T))
    motif = zero(eltype(T))
    for j in 1:n, i in 1:n
        i < j && (schur += T[i, j]^2)
        motif += (M[i, j] * T[i, j])^2
    end
    return (schur = schur, motif = motif, total = lambda * schur + (1 - lambda) * motif)
end

reference_band(n, beta) = [i > j + beta ? 1.0 : 0.0 for i in 1:n, j in 1:n]

@testset "masks" begin
    @test band_mask(5, 1) == reference_band(5, 1)
    @test band_mask(5, 3) == reference_band(5, 3)
    @test chain_mask(6) == reference_band(6, 1)
    # beta = n - 1 leaves no penalized entry (paper Appendix B.1 range).
    @test iszero(band_mask(4, 3))
    @test_throws ArgumentError band_mask(4, 0)
    @test_throws ArgumentError band_mask(4, 4)
end

@testset "losses match independent sums" begin
    rng = Xoshiro(20261106)
    for n in (1, 2, 3, 7)
        A = randn(rng, n, n)
        Q = Matrix(qr(randn(rng, n, n)).Q)
        for M in ((n == 1 ? zeros(1, 1) : band_mask(n, 1)), rand(rng, n, n))  # binary and nonbinary weights
            for lambda in (0.0, 0.5, 1.0)
                ref = reference_losses(A, M, lambda, Q)
                got = motif_losses(A, M, lambda, Q)
                @test isapprox(got.schur, ref.schur; rtol = 1e-12, atol = 1e-14)
                @test isapprox(got.motif, ref.motif; rtol = 1e-12, atol = 1e-14)
                @test isapprox(got.total, ref.total; rtol = 1e-12, atol = 1e-14)
            end
        end
    end
end

@testset "loss orientation and mask squaring" begin
    # T strictly lower except one upper entry: only the Schur term sees it.
    A = [1.0 2.0 0.0; 0.5 1.0 0.0; 3.0 4.0 1.0]
    Q = Matrix{Float64}(I, 3, 3)
    M = [0 0 0; 0 0 0; 2.0 0 0]  # weight 2 on the (3,1) entry
    L = motif_losses(A, M, 0.5, Q)
    @test L.schur == 2.0^2           # only (1,2) is strictly upper
    @test L.motif == (2.0 * 3.0)^2   # the mask weight is squared with the entry
    @test L.total == 0.5 * 4.0 + 0.5 * 36.0
end

@testset "zero and scaled inputs" begin
    rng = Xoshiro(20261106)
    n = 5
    Q = Matrix(qr(randn(rng, n, n)).Q)
    M = chain_mask(n)
    Z = motif_losses(zeros(n, n), M, 0.5, Q)
    @test Z.schur == 0 && Z.motif == 0 && Z.total == 0
    A = randn(rng, n, n)
    L1 = motif_losses(A, M, 0.5, Q)
    L3 = motif_losses(3A, M, 0.5, Q)
    @test isapprox(L3.total, 9 * L1.total; rtol = 1e-12)
end

@testset "motif score" begin
    Ttrue = [1.0 0 0; 2.0 3.0 0; 0 4.0 5.0]
    @test motif_score(Ttrue, Ttrue) == 1.0
    That = [1.0 1.0 0; 2.0 3.0 0; 0 4.0 5.0]
    @test isapprox(motif_score(That, Ttrue), (sum(abs2, That) - 1.0) / sum(abs2, That))
    # Support uses the |T_ij| > 1e-6 rule of paper Appendix D.1.
    @test motif_score(That, [1.0 1e-7 0; 2.0 3.0 0; 0 4.0 5.0]) == motif_score(That, Ttrue)
    # Undefined for a zero estimate: missing, not a perfect score.
    @test ismissing(motif_score(zeros(3, 3), Ttrue))
end

@testset "public losses and gradients reject mismatched sizes" begin
    A = zeros(5, 5)
    A[1, 5] = 2.0                       # nodes 1 and 5 are neighbours on the five-node ring
    Q = Matrix{Float64}(I, 5, 5)
    evaluations = (
        (M, Q) -> motif_losses(A, M, 0.5, Q),
        (M, Q) -> motif_egrad(A, M, 0.5, Q),
        (M, Q) -> motif_losses(A, M, 0.5, Q; schur_penalty = ComplexSchurPenalty(first_superdiag_weight = 1.0)),
        (M, Q) -> motif_egrad(A, M, 0.5, Q; schur_penalty = ComplexSchurPenalty(first_superdiag_weight = 1.0)),
        (M, Q) -> epg_losses(A, M, 0.25, 0.75, Q),
        (M, Q) -> epg_egrad(A, M, 0.25, 0.75, Q))
    for f in evaluations
        for n in (4, 6)
            @test_throws ArgumentError f(circular_band_mask(n, 1), Q)
        end
        @test_throws ArgumentError f(zeros(5, 6), Q)
        @test_throws ArgumentError f(circular_band_mask(5, 1), Q[:, 1:4])
        f(circular_band_mask(5, 1), 2 .* Q .+ 0.1)        # a nonorthogonal square Q is allowed
    end
    @test_throws ArgumentError motif_losses(zeros(5, 4), zeros(5, 4), 0.5, Q)
    @test epg_losses(A, circular_band_mask(5, 1), 0.0, 0.0, Q).band == 0
end

@testset "an implicit identity operand matches the dimensioned one" begin
    A, M = [1.0 3; 4 2], [0.0 0.5; 2 0]
    Q, Id = [0.6 -0.8; 0.8 0.6], [1.0 0; 0 1]
    complex_penalty = ComplexSchurPenalty(first_superdiag_weight = 1.0)
    motif = ((A, M, Q) -> motif_losses(A, M, 0.5, Q), (A, M, Q) -> motif_egrad(A, M, 0.5, Q),
        (A, M, Q) -> motif_losses(A, M, 0.5, Q; schur_penalty = complex_penalty),
        (A, M, Q) -> motif_egrad(A, M, 0.5, Q; schur_penalty = complex_penalty))
    epg = ((A, M, Q) -> epg_losses(A, M, 0.25, 0.75, Q), (A, M, Q) -> epg_egrad(A, M, 0.25, 0.75, Q))
    for f in motif
        @test f(A, M, I) == f(A, M, Id)
        @test_throws ArgumentError f(A, zeros(3, 3), I)
    end
    for f in (motif..., epg...)
        @test f(A, I, Q) == f(A, Id, Q)
        @test f(I, M, Q) == f(Id, M, Q)
        @test_throws ArgumentError f(I, zeros(3, 3), Q)
        @test_throws ArgumentError f(A, I, zeros(3, 3))
    end
end
