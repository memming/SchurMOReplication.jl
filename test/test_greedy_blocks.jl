using SchurMOReplication
using Test
using LinearAlgebra
using Random

include("five_by_five_fixtures.jl")
include("two_pair_5x5_fixture.jl")

# Exact two-complex-pair oracle (shared literals in two_pair_5x5_fixture.jl): lower
# quasi-Schur T with blocks I+2J, -I+3J and 4, A = Q5 * T * Q5'. Under the chain mask
# the motif cost is 9 at Q5 (only T[3,1] = 3 is penalized) and 0 at Q5 * R, with R's
# first block the Givens [c s; -s c], c = 4/5, s = 3/5 (theta* = atan(3, 4)).
const T2P = TWO_PAIR_5.T
const A2P = TWO_PAIR_5.A
const THETA = TWO_PAIR_5.witness_angle
const F5 = reverse(1:5)
const GATE = 1e-10          # practical motif gap gate; the exact certificate is the rational JSON

# Canonical upper pair of the oracle, U = F T F and Z = Q5 F, in working type W.
oracle(W = Float64) = (A = W.(A2P), U = W.(T2P[F5, F5]), Z = W.(Q5[:, F5]))
core(A, U, Z; orders = [[1, 2, 3]], grid = [0.0, THETA], sweeps = 0, passes = 2,
        neighborhood = :adjacent_swaps, kw...) =
    SchurMOReplication.__greedy_blocks(A, chain_mask(5), U, Z, orders, grid, sweeps, passes; neighborhood, kw...)
lower_blocks(record) = record.block_sizes

@testset "greedy blocks: canonical-state and input validation" begin
    # The shared literals are exactly the oracle: A = Q5 T Q5', motif 9 at Q5, witness angle.
    @test A2P == Q5 * T2P * Q5' && sum(abs2, A2P) == 120 && THETA == atan(3, 4)
    o = oracle()
    @test SchurMOReplication.__greedy_canonical(o.A, o.U, o.Z) == [1, 2, 2]          # upper order
    # Structural defects with consistent geometry (A = Z U Z'), so only the canonical
    # form check can reject them. Upper layout: 1x1 (row 1), 2x2 (rows 2:3), 2x2 (rows 4:5).
    bad(U) = @test_throws ArgumentError SchurMOReplication.__greedy_canonical(o.Z * U * o.Z', U, o.Z)
    U = copy(o.U); U[4, 1] = 1e-3; bad(U)                                  # below first subdiagonal
    U = copy(o.U); U[4, 3] = 0.5; bad(U)        # subdiagonal between two standardized 2x2 blocks
    U = copy(o.U); U[2, 2] += 1e-3; bad(U)                                 # unequal 2x2 diagonal
    U = copy(o.U); U[2, 3] = -U[2, 3]; bad(U)                              # same-sign off-diagonals
    U = copy(o.U); U[1, 5] += 1e-3                                         # pair no longer reconstructs A
    @test_throws ArgumentError SchurMOReplication.__greedy_canonical(o.A, U, o.Z)
    @test_throws ArgumentError SchurMOReplication.__greedy_canonical(o.A, o.U, 2 * o.Z)   # Z not orthogonal
    # Stale pair: the rotated factor with the unrotated basis (reconstruction error^2 = 10).
    Rm = Matrix{Rational{Int}}(I, 5, 5); Rm[1:2, 1:2] = [4//5 3//5; -3//5 4//5]
    stale = Float64.((Rm' * T2P * Rm)[F5, F5])
    @test sum(abs2, Q5 * (Rm' * T2P * Rm) * Q5' - A2P) == 10
    @test_throws ArgumentError SchurMOReplication.__greedy_canonical(o.A, stale, o.Z)
    # Repeated returned eigenvalues are outside the distinct-spectrum scope.
    Ur = [2.0 1.0; 0.0 2.0]
    @test_throws ArgumentError SchurMOReplication.__greedy_blocks(Ur, zeros(2, 2), Ur, Matrix(1.0I, 2, 2),
        [[1, 2]], [0.0], 0, 0; neighborhood = :adjacent_swaps)
    for grid in ([THETA], [0.0, pi], [0.0, NaN], [0.0, 0.5, 0.5], [0.0, -0.1])
        @test_throws ArgumentError greedy_schur_blocks(o.A, chain_mask(5); block_orders = [[1, 2, 3]],
            angle_grid = grid, max_sweeps = 0, max_angle_sweeps = 1, neighborhood = :adjacent_swaps)
    end
    @test_throws ArgumentError greedy_schur_blocks(o.A, chain_mask(5); block_orders = [[1, 2, 3]],
        angle_grid = [0.0], max_sweeps = 0, max_angle_sweeps = -1, neighborhood = :adjacent_swaps)
    @test_throws ArgumentError core(o.A, o.U, o.Z; orders = [[1, 2, 3, 4, 5]])   # permutes blocks, m = 3
end

@testset "greedy blocks: rotation convention, sign invariance, nonnormal block" begin
    G = LinearAlgebra.Givens(1, 2, 0.8, 0.6)
    @test LinearAlgebra.rmul!(Matrix(1.0I, 2, 2), G) == [0.8 0.6; -0.6 0.8]
    o = oracle()
    L = o.U[F5, F5]
    cost(theta) = SchurMOReplication.__motif_losses(SchurMOReplication.__greedy_rotated(L,
        SchurMOReplication.__greedy_rotations([1, 3], [theta, 0.0], Float64)), chain_mask(5), 0).motif
    @test cost(0.0) == 9 && cost(THETA) <= GATE
    @test isapprox(cost(pi - THETA), 576 / 25; rtol = 1e-12)               # wrong orientation R*T*R'
    @test isapprox(cost(0.3 + pi / 2), cost(0.3 + pi / 2 - pi); rtol = 1e-12)   # period pi
    # A reflection is a rotation times a sign flip: identical squared motif cost.
    S = Diagonal([1.0, -1.0, 1.0, 1.0, 1.0])
    C = SchurMOReplication.__greedy_rotated(L, SchurMOReplication.__greedy_rotations([1], [0.3], Float64))
    @test SchurMOReplication.__motif_losses(S * C * S, chain_mask(5), 0).motif == SchurMOReplication.__motif_losses(C, chain_mask(5), 0).motif
    # Nonnormal standardized block: rotation leaves the equal-diagonal form (37/25, 13/25).
    Bn = [1.0 2.0; -3.0 1.0]
    Rn = SchurMOReplication.__greedy_rotated(Bn, SchurMOReplication.__greedy_rotations([1], [THETA], Float64))
    @test isapprox(diag(Rn), [37 / 25, 13 / 25]; rtol = 1e-12)
end

@testset "greedy blocks: exact oracle witness from the supplied canonical state" begin
    o = oracle()
    U0, Z0 = copy(o.U), copy(o.Z)
    before = copy(Random.default_rng())
    fit = core(o.A, o.U, o.Z)
    r = only(fit.restarts)
    @test fit.status == :ok && fit.selected == 1 && r.valid
    @test r.initial_zero_angle_motif_loss == 9 && r.factor_motif_loss <= GATE && r.motif_loss <= GATE
    @test r.angles == [THETA, 0.0] && r.block_sizes == [2, 2, 1] && r.order == [1, 2, 3]
    @test norm(r.Q - Float64.(Q5) * [[0.8 0.6; -0.6 0.8] zeros(2, 3); zeros(3, 2) I]) < 1e-14
    @test r.T == r.Q' * (o.A * r.Q) && norm(r.Q' * r.Q - I) <= r.geometry_tolerance
    @test o.U == U0 && o.Z == Z0 && copy(Random.default_rng()) == before   # canonical state never mutated
    # Without the witness angle in the grid the profile cannot reach it (uniform 16 is separate).
    r16 = only(core(o.A, o.U, o.Z; grid = collect(range(0, pi; length = 17))[1:16]).restarts)
    @test r16.valid && 0 < r16.factor_motif_loss < 9
    # Float32 working precision: rotations and geometry in Float32.
    o32 = oracle(Float32)
    r32 = only(core(o32.A, o32.U, o32.Z).restarts)
    @test r32.valid && eltype(r32.Q) == Float32 && r32.factor_motif_loss <= 1f-4
end

@testset "greedy blocks: mixed adjacent moves, paired geometry and caps" begin
    o = oracle()
    eig(r, k) = begin
        rows = cumsum([1; r.block_sizes[1:end - 1]])[k]
        sort(eigvals(r.T[rows:rows + r.block_sizes[k] - 1, rows:rows + r.block_sizes[k] - 1]); by = z -> (real(z), imag(z)))
    end
    spectra = Dict(1 => [1 - 2im, 1 + 2im], 2 => [-1 - 3im, -1 + 3im], 3 => [4.0 + 0im])
    for order in ([2, 1, 3], [1, 3, 2], [3, 1, 2], [3, 2, 1])            # 2x2/2x2, 2x2/1x1, 1x1/2x2 moves
        r = only(core(o.A, o.U, o.Z; orders = [order], grid = [0.0], passes = 0).restarts)
        @test r.valid && r.order == order && r.block_sizes == [(2, 2, 1)[k] for k in order]
        @test norm(r.Q' * r.Q - I) <= r.geometry_tolerance && r.reconstruction_error <= r.geometry_tolerance
        @test all(isapprox(eig(r, p), spectra[order[p]]; atol = 1e-12) for p in 1:3)
        @test isequal(r.factor_motif_loss, r.initial_factor_motif_loss) && r.stop == :max_sweeps
    end
    # Outer sweeps and angle passes: monotone history, finite caps recorded.
    fit = core(o.A, o.U, o.Z; orders = [[3, 2, 1], [2, 3, 1]], grid = collect(range(0, pi; length = 9))[1:8],
        sweeps = 3, passes = 1)
    for r in fit.restarts
        @test r.valid && all(<(0), diff(r.loss_history)) && r.sweeps <= 3 && r.angle_passes <= 1
        @test r.stop in (:no_improvement, :max_sweeps) && r.angle_stop in (:angles_unchanged, :angle_pass_cap)
        @test r.motif_loss <= r.initial_factor_motif_loss + 1e-10 && isapprox(abs(det(r.Q)), 1)
    end
    @test fit.profile.initialization == :zero_angles && fit.profile.max_angle_sweeps == 1
    @test fit.selected == argmin([r.factor_motif_loss for r in fit.restarts])
end

@testset "greedy blocks: all swaps exchange two blocks in place; adjacent pairs bitwise" begin
    o = oracle()
    # Factors after every reorder of sweep 1 from [1, 2, 3] (no initial move): all swaps
    # build (1, 2), then (1, 3) by two moves, then (2, 3); adjacent swaps (1, 2), (2, 3).
    function states(neighborhood)
        seen = Tuple{Matrix{Float64}, Matrix{Float64}}[]
        capture!(T, Q, from, to) = (info = SchurMOReplication.__greedy_trexc!(T, Q, from, to);
            push!(seen, (copy(T), copy(Q))); info)
        r = only(core(o.A, o.U, o.Z; grid = [0.0], sweeps = 1, passes = 0, neighborhood,
            reorder! = capture!).restarts)
        return r, seen
    end
    ra, all_states = states(:all_swaps)
    rj, adjacent_states = states(:adjacent_swaps)
    @test ra.candidate_evaluations == 3 && rj.candidate_evaluations == 2
    @test length(all_states) == 4 && length(adjacent_states) == 2
    @test isequal(all_states[1], adjacent_states[1]) && isequal(all_states[4], adjacent_states[2])
    # (1, 3) exchanges the 2x2 block 1 and the 1x1 block 3 around block 2: lower order
    # [3, 2, 1]; upper layout 2x2 (block 1), 2x2 (block 2, in place), 1x1 (block 3).
    U, Z = all_states[3]
    tolerance = 200 * 5 * eps()
    @test SchurMOReplication.__greedy_block_sizes(U) == [2, 2, 1]
    @test norm(Z' * Z - I) <= tolerance && norm(Z * U * Z' - o.A) / max(1, norm(o.A)) <= tolerance
    spectrum(rows) = sort(eigvals(U[rows, rows]); by = z -> (real(z), imag(z)))
    @test isapprox(spectrum(1:2), [1 - 2im, 1 + 2im]; atol = 1e-12) &&
          isapprox(spectrum(3:4), [-1 - 3im, -1 + 3im]; atol = 1e-12) && isapprox(U[5, 5], 4; atol = 1e-12)
    @test ra.neighborhood == :all_swaps && ra.accepted_pairs isa Vector{Vector{Int}} && !haskey(ra, :accepted_swaps)
end

@testset "greedy blocks: incremental angle scoring makes the full-cost decisions" begin
    grid = collect((0:15) .* (pi / 16))
    # Equal records and the same decision at every angular visit (traces), both
    # neighborhoods; returns the incremental fits.
    function same(A, M, orders, grid, sweeps, passes)
        F = schur(A)
        map((:adjacent_swaps, :all_swaps)) do neighborhood
            run(incremental, trace) = SchurMOReplication.__greedy_blocks(A, M, F.T, F.Z, orders, grid, sweeps, passes;
                neighborhood, incremental, trace)
            fast_trace, full_trace = Any[], Any[]
            fast, full = run(true, fast_trace), run(false, full_trace)
            @test fast.selected == full.selected && isequal(fast_trace, full_trace)
            @test all(all(k -> isequal(a[k], b[k]), keys(b)) for (a, b) in zip(fast.restarts, full.restarts))
            fast
        end
    end
    # Seeded 12x12 Gaussian input with several 2x2 blocks, under the chain mask and under a
    # dense random mask (the chain mask leaves every 2x2 core term at zero weight).
    rng = Xoshiro(20261225)
    A = randn(rng, 12, 12)
    m = length(SchurMOReplication.__greedy_block_sizes(schur(A).T))
    orders = [collect(1:m), randperm(rng, m)]
    for M in (chain_mask(12), rand(rng, 12, 12))
        adjacent, all_swaps = same(A, M, orders, grid, 100, 10)
        @test all(r -> r.valid && r.stop == :no_improvement && any(!iszero, r.angles),
            [adjacent.restarts; all_swaps.restarts])
        @test any(r -> any(pq -> pq[2] > pq[1] + 1, r.accepted_pairs), all_swaps.restarts)
    end
    # A modular mask (strictly lower off-block weights, modules 5, 4, 3): blocks inside a
    # module are tied, every trial is costed in full by the batch and roundoff decides.
    labels = [1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3]
    same(A, [labels[i] > labels[j] ? 1.0 : 0.0 for i in 1:12, j in 1:12], orders, grid, 100, 10)
    # Roundoff-level ties of partial costs: pi/8 and 9pi/16 tie in
    # partial cost but not in full cost; a discarded candidate's decision.
    same([5.0 1 0 0 -1; 0 3 -1 1 -2; 0 3 3 0 0; 0 0 0 1 -2; 0 0 0 2 1], chain_mask(5), [[1, 2, 3]], grid, 100, 10)
    same([5.0 2 0 1 -2; 0 4 0 0 1; 0 0 3 0 0; 0 0 0 1 -2; 0 0 0 2 1], chain_mask(5), [[1, 2, 3, 4]], grid, 100, 10)
    # A finite partial cost beside an overflowing full cost: the search is incomplete.
    overflow = same([0.0 5 0; -2 0 0; 0 0 2], Matrix(Diagonal(fill(5e153, 3))), [[1, 2]], [0.0, pi / 4], 1, 10)
    @test all(f -> only(f.restarts).stop == :incomplete_angular_search, overflow)
    # A superdiagonal-only mask on one 2x2 block: the cost falls from 25 to 4 at pi/2.
    for f in same([1.0 -2; 5 1], [0.0 1; 0 0], [[1]], [0.0, pi / 2], 1, 10)
        r = only(f.restarts)
        @test isapprox(r.initial_zero_angle_motif_loss, 25) && isapprox(r.factor_motif_loss, 4) && r.angles == [pi / 2]
    end
    # A Float32 grid is read in Float64 on both paths, and a real
    # mask of mixed precision (abstract element type) is accepted by the public entry.
    same([0.0 1; -1 0], [0.0 1; 0 0], [[1]], Float32[0, pi / 4], 0, 1)
    r = only(greedy_schur_blocks([1.0 -2; 5 1], Real[0.0f0 1.0; 0.0 0.0]; block_orders = [[1]],
        angle_grid = [0.0, pi / 2], max_sweeps = 1, max_angle_sweeps = 10, neighborhood = :adjacent_swaps).restarts)
    @test isapprox(r.factor_motif_loss, 4) && r.angles == [pi / 2]
end

@testset "greedy blocks: incomplete neighborhoods keep the last valid pair" begin
    o = oracle()
    calls = Ref(0)
    # The first move (initial reorder) succeeds; the next LAPACK reorder fails.
    failing!(T, Q, from, to) = (calls[] += 1; calls[] == 1 ? SchurMOReplication.__greedy_trexc!(T, Q, from, to) : 1)
    r = only(core(o.A, o.U, o.Z; orders = [[2, 1, 3]], sweeps = 2, reorder! = failing!).restarts)
    @test r.valid && r.stop == :incomplete_neighborhood && r.failure.kind == :lapack_neighbor
    @test r.order == [2, 1, 3] && isempty(r.accepted_swaps)
    # A reorder that splits a 2x2 block is detected from the factor, not ignored. After
    # the initial reorder the upper layout is 1x1, 2x2, 2x2; zeroing T[3, 2] splits the
    # first 2x2 block (upper rows 2:3) on the next move.
    calls[] = 0
    splitting!(T, Q, from, to) = (calls[] += 1; info = SchurMOReplication.__greedy_trexc!(T, Q, from, to);
        calls[] == 2 && (T[3, 2] = 0.0); info)
    r = only(core(o.A, o.U, o.Z; orders = [[2, 1, 3]], sweeps = 2, reorder! = splitting!).restarts)
    @test r.valid && r.stop == :incomplete_neighborhood && r.failure.kind == :block_structure_changed
    @test r.order == [2, 1, 3]
end

@testset "greedy blocks: all-1x1 inputs reuse the scalar restart bitwise" begin
    A, M = Float64.(CHAIN_5.A), chain_mask(5)
    orders = [collect(1:5), [2, 4, 1, 5, 3]]
    scalar = greedy_schur(A, M; orders, max_sweeps = 10, neighborhood = :adjacent_swaps)
    blocks = greedy_schur_blocks(A, M; block_orders = orders, angle_grid = [0.0, 1.0], max_sweeps = 10,
        max_angle_sweeps = 2, neighborhood = :adjacent_swaps)
    @test blocks.status == scalar.status && blocks.selected == scalar.selected
    for (b, s) in zip(blocks.restarts, scalar.restarts)
        @test all(isequal(getproperty(b, k), getproperty(s, k)) for k in keys(s))
        @test b.block_sizes == ones(Int, 5) && isempty(b.angles) && b.angle_stop == :no_complex_blocks
    end
    # Public entry on the complex-spectrum oracle: LAPACK's gauge, so only validity and descent.
    fit = greedy_schur_blocks(Float64.(A2P), chain_mask(5); block_orders = [[1, 2, 3], [3, 2, 1]],
        angle_grid = [0.0, THETA], max_sweeps = 2, max_angle_sweeps = 2,
        neighborhood = :adjacent_swaps)
    @test fit.status == :ok && all(r -> r.valid && r.motif_loss <= r.initial_zero_angle_motif_loss + 1e-10, fit.restarts)
    @test sort(fit.restarts[1].block_sizes) == [1, 2, 2]
end

@testset "greedy blocks: audit state, failure schema, one-pass grid, nonfinite angles" begin
    o = oracle()
    rev = 5:-1:1
    # Owned canonical factor, basis and applied rotations reproduce Q and the factor cost bitwise.
    r = only(core(o.A, o.U, o.Z; orders = [[3, 2, 1]], grid = [0.0, THETA, 1.0], sweeps = 2).restarts)
    Qr = r.canonical_Q[:, rev]
    foreach(G -> LinearAlgebra.rmul!(Qr, G), r.rotations)
    @test r.valid && Qr == r.Q && r.canonical_T !== o.U && r.canonical_Q !== o.Z
    @test SchurMOReplication.__motif_losses(SchurMOReplication.__greedy_rotated(r.canonical_T[rev, rev], r.rotations),
        chain_mask(5), 0).motif == r.factor_motif_loss
    @test SchurMOReplication.__greedy_canonical(o.A, r.canonical_T, r.canonical_Q) isa Vector{Int}   # canonical pair of A
    @test [(G.i1, G.i2, G.c, G.s) for G in r.rotations] ==
          [(row, row + 1, cos(t), sin(t)) for (row, t) in zip(r.rotation_rows, r.angles)]
    o32 = oracle(Float32)
    r32 = only(core(o32.A, o32.U, o32.Z).restarts)
    @test eltype(r32.rotations) == LinearAlgebra.Givens{Float32} && eltype(r32.canonical_T) == Float32
    s = only(greedy_schur_blocks(Float64.(CHAIN_5.A), chain_mask(5); block_orders = [collect(1:5)],
        angle_grid = [0.0], max_sweeps = 3, max_angle_sweeps = 1, neighborhood = :adjacent_swaps).restarts)
    @test isempty(s.rotations) && s.canonical_Q[:, rev] == s.Q
    # Initial Schur failure (injected): the mixed-record schema and the profile are kept.
    failing(_) = throw(LinearAlgebra.LAPACKException(1))
    f = SchurMOReplication.__greedy_schur_blocks(o.A, chain_mask(5), failing; block_orders = [[1, 2, 3]],
        angle_grid = [0.0], max_sweeps = 1, max_angle_sweeps = 1, neighborhood = :adjacent_swaps)
    fr = only(f.restarts)
    @test f.status == :all_failed && f.selected === nothing && f.profile.initialization == :zero_angles
    @test fr.stop == :schur_failure && !fr.valid && fr.canonical_T === nothing && isempty(fr.rotations)
    @test Set(keys(fr)) == Set(keys(r)) == Set(keys(s))
    # A one-pass angle-grid iterator is read once.
    p = greedy_schur_blocks(o.A, chain_mask(5); block_orders = [[1, 2, 3]],
        angle_grid = Iterators.Stateful([0.0, THETA]), max_sweeps = 0, max_angle_sweeps = 1,
        neighborhood = :adjacent_swaps)
    @test p.profile.angle_grid == [0.0, THETA]
    # A nonfinite trial cost makes the angular search incomplete, not an unchanged pass,
    # and is propagated at initialization with the last finite state kept.
    L, Mbig = [0.0 5.0; -2.0 0.0], Matrix(Diagonal(fill(1e154, 2)))
    a = SchurMOReplication.__greedy_angles(L, Mbig, [1], [0.0, Float64(pi) / 4], 1)
    @test a.cost == 0 && a.angles == [0.0] && a.stop == :nonfinite_angle_cost &&
          a.failure == (block = 1, angle = Float64(pi) / 4)
    U2 = L[2:-1:1, 2:-1:1]                                      # canonical upper form of L
    r2 = only(SchurMOReplication.__greedy_blocks(U2, Mbig, U2, Matrix(1.0I, 2, 2), [[1]], [0.0, Float64(pi) / 4], 1, 1;
        neighborhood = :adjacent_swaps).restarts)
    @test r2.stop == :incomplete_angular_search && r2.failure.kind == :nonfinite_angle_cost &&
          r2.failure.phase == :initial && r2.valid && r2.factor_motif_loss == 0 && r2.angles == [0.0]
end

@testset "matrix-shaped angle grid" begin
    # The public validator accepts any array of angles; a 1x2 grid must behave as its
    # column-major vector, as it did before the batched angle costing.
    A = [1.0 -2; 5 1]
    M = [0.0 1; 0 0]
    for neighborhood in (:adjacent_swaps, :all_swaps)
        g = greedy_schur_blocks(A, M; block_orders = [[1]], angle_grid = [0.0 pi/2],
            max_sweeps = 0, max_angle_sweeps = 1, neighborhood)
        r = g.restarts[g.selected]
        @test r.angles == [pi/2] && r.factor_motif_loss == 4.0
    end
end
