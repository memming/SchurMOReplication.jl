using SchurMOReplication
using Test

@testset "cyclic Kendall error: independent of the index type" begin
    groups = [[1, 2], [3, 4], [5]]
    p = [1, 3, 4, 2, 5]
    # Independent count: rotate and reflect the lists, then count inversions.
    function disagreements(q, i)
        g = circshift(groups, 1 - i)
        return count(findfirst(==(x), q) > findfirst(==(y), q)
                     for a in eachindex(g) for b in (a + 1):length(g) for x in g[a] for y in g[b])
    end
    for ring in (p, reverse(p))
        rotations = [circshift(q, j) for q in (ring, reverse(ring)) for j in 0:4]
        fewest = minimum(disagreements(q, i) for q in rotations for i in 1:3)
        result = cyclic_kendall_error(groups, ring)
        @test fewest == 1 && result.discordant == fewest && result.comparable == 8
        # The full result, including the tie-broken alignment.
        @test cyclic_kendall_error(groups, UInt64.(ring)) == result
        @test cyclic_kendall_error([UInt64.(g) for g in groups], UInt8.(ring)) == result
    end
    # Only a reflected alignment is perfect.
    singles = [[1], [2], [3], [4]]
    reflected = cyclic_kendall_error(singles, [4, 3, 2, 1])
    @test reflected.discordant == 0 && reflected.alignment.reflected
    @test cyclic_kendall_error(singles, UInt64[4, 3, 2, 1]) == reflected
end
