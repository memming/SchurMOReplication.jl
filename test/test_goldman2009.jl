using Test

include(joinpath(@__DIR__, "..", "examples", "goldman2009.jl"))
using .Goldman2009

@testset "Goldman chain response against direct high-precision sums" begin
    for (s, n) in ((0.0, 5), (0.5, 5), (3.0, 1), (20.0, 100), (105.0f0, 100), (105.0, 100),
            (745.0, 800), (746.0, 800), (800.0, 800), (2000.0, 100),
            (Float16(4096), 4096))
        x = big(s)
        reference = [exp(-x) * x^k / factorial(big(k)) for k in 0:(n - 1)]
        z = chain_modes(s, n)
        T = typeof(s)
        @test eltype(z) == T && length(z) == n
        # Each Float64 step of the recurrence rounds twice, and the result rounds once to T;
        # floatmin(T) covers subnormal modes.
        @test all(abs.(z .- reference) .<= (eps(T) + 2 * (n + 1) * eps()) .* reference .+ floatmin(T))
        @test isapprox(equal_readout(s, n), T(sum(reference)); rtol = 2 * (n + 1) * eps(T), atol = floatmin(T))
    end
    # The bound n - 1 = 4095 is not a Float16: the largest mode is still the last one.
    @test last(chain_modes(Float16(4096), 4096)) == Float16(0.006233)
    @test chain_modes(0.0, 3) == [1, 0, 0]
    @test chain_modes(1.0, 0) == Float64[] && all(isnan, chain_modes(NaN, 3))
    @test isapprox(chain_modes(2, 3), exp(-2) .* [1, 2, 2])      # integer times are promoted
end
