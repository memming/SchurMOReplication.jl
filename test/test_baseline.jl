using SchurMOReplication
using Test
using LinearAlgebra
using Random

include("structure_helpers.jl")

@testset "naive lower Schur baseline" begin
    rng = Xoshiro(20261106)
    for n in (1, 2, 5, 12)
        A = randn(rng, n, n)
        Q, T = lower_schur(A)
        scale = max(1, opnorm(A))
        @test norm(Q' * Q - I) < 100 * n * eps()
        @test norm(Q * T * Q' - A) < 100 * n * eps() * scale
        @test is_lower_quasi_triangular(T; tol = 100 * n * eps() * scale)
        # Same spectrum as A (sorted for comparison).
        sortc = v -> sort(v; by = z -> (real(z), imag(z)))
        @test isapprox(sortc(eigvals(T)), sortc(eigvals(A)); rtol = 1e-8)
    end
end

@testset "lower baseline reverses LAPACK order; transposition is not a conversion" begin
    rng = Xoshiro(20261106)
    n = 6
    Qtrue = Matrix(qr(randn(rng, n, n)).Q)
    Ttrue = Diagonal(collect(1.0:n)) + 3 * diagm(-1 => ones(n - 1))  # real, nonnormal
    A = Qtrue * Ttrue * Qtrue'
    F = schur(A)
    Q, T = lower_schur(A)
    @test isapprox(diag(T), reverse(diag(F.T)))
    # Negative control: the transpose of LAPACK's factor is a Schur form of A',
    # not of A, so it does not reconstruct this nonnormal A.
    @test norm(F.Z * F.T' * F.Z' - A) > 1
end
