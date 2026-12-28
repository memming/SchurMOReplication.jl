using Test

include(joinpath(@__DIR__, "..", "examples", "goldman2009.jl"))
using .Goldman2009

@testset "Goldman chain response against direct high-precision sums" begin
    for (s, n) in ((0.0, 5), (0.5, 5), (3.0, 1), (20.0, 100), (105.0f0, 100), (105.0, 100),
            (745.0, 800), (746.0, 800), (800.0, 800), (2000.0, 100))
        x = big(s)
        reference = [exp(-x) * x^k / factorial(big(k)) for k in 0:(n - 1)]
        z = chain_modes(s, n)
        T = typeof(s)
        @test eltype(z) == T && length(z) == n
        # Each step of the recurrence rounds twice; floatmin(T) covers subnormal modes.
        @test all(abs.(z .- reference) .<= 2 * (n + 1) * eps(T) .* reference .+ floatmin(T))
        @test isapprox(equal_readout(s, n), T(sum(reference)); rtol = 2 * (n + 1) * eps(T), atol = floatmin(T))
    end
    @test chain_modes(0.0, 3) == [1, 0, 0]
    @test chain_modes(2, 3) ≈ exp(-2) .* [1, 2, 2]      # integer times are promoted
end
