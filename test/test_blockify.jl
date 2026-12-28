using SchurMOReplication
using Test
using LinearAlgebra
using Random

include("five_by_five_fixtures.jl")

const SOLVER = SolverOptions(max_iterations = 2000)
settings(; min = 2, depth = 5, tol = 0.005, size_guard = :at_most_one_cut, split_loss = :raw) =
    (; min_block_size = min, max_depth = depth, offblock_tol = tol, size_guard, split_loss)

# Scripted evaluate_split: outcome by path, identity split basis, calls recorded.
function scripted(outcomes)
    calls = Any[]
    evaluate(path, A) = (push!(calls, path); merge((Q = Matrix(1.0I, size(A)...),), outcomes[path]))
    return evaluate, calls
end
tree(outcomes, A, s) = (e = scripted(outcomes); nodes = Any[];
    r = SchurMOReplication.__blockify_tree(e[1], A, s; nodes); (; Q = r[1], boundaries = r[2], nodes, calls = e[2]))

@testset "blockify controller: guards, ratio, failures, order (scripted)" begin
    I5 = Matrix(1.0I, 5, 5)
    t = tree(Dict(), I5, settings(depth = 0))
    @test isempty(t.calls) && only(t.nodes).outcome == :max_depth && isempty(t.boundaries)
    # Size guard: m = 2*min splits only under :no_legal_cut (the published rule).
    I4 = Matrix(1.0I, 4, 4)
    @test only(tree(Dict(), I4, settings()).nodes).outcome == :size_guard
    t = tree(Dict(() => (status = :complete, cut = 2, loss = 0.0)), I4, settings(size_guard = :no_legal_cut))
    @test t.calls == [()] && t.boundaries == [2] && t.nodes[1].outcome == :split
    # Zero energy: undefined ratio, no starts requested, no fits.
    t = tree(Dict(), zeros(5, 5), settings())
    @test isempty(t.calls) && only(t.nodes).outcome == :zero_input && only(t.nodes).ratio === nothing
    # Ratio acceptance is strict: energy 100, loss 0.5 gives ratio 0.005 = tol (rejected).
    A = Matrix(Diagonal([10.0, 0, 0, 0, 0]))
    @test only(tree(Dict(() => (status = :complete, cut = 2, loss = 0.5)), A, settings()).nodes).outcome == :ratio_rejected
    @test tree(Dict(() => (status = :complete, cut = 2, loss = 0.4999)), A, settings()).nodes[1].outcome == :split
    # Acceptance by the mode's quantity: the balanced cut of a 4x4 node (energy 4) with raw
    # fraction 0.03 has loss* = 4^2 / (2*2*2) * 0.03 = 0.06, which BestSplit returns as loss.
    l = SchurMOReplication.__cut_losses(4, 2, 0.12, 4.0)
    @test isapprox(l.fraction, 0.03) && isapprox(l.normalized_loss, 0.06)
    g = (size_guard = :no_legal_cut, tol = 0.04)
    @test tree(Dict(() => (status = :complete, cut = 2, loss = l.loss)), I4, settings(; g...)).nodes[1].outcome == :split
    normalized = Dict(() => (status = :complete, cut = 2, loss = l.normalized_loss))
    root = only(tree(normalized, I4, settings(; g..., split_loss = :size_normalized)).nodes)
    @test root.outcome == :ratio_rejected && root.ratio == l.normalized_loss
    @test tree(normalized, I4, settings(; g..., split_loss = :size_normalized, tol = Inf)).nodes[1].outcome == :split
    # Only no valid cut gives a failed leaf; an incomplete comparison may still split.
    @test only(tree(Dict(() => (status = :all_failed, cut = nothing, loss = nothing)), I5, settings()).nodes).outcome == :all_failed
    t = tree(Dict(() => (status = :incomplete, cut = 2, loss = 0.0)), I5, settings())
    @test t.nodes[1].outcome == :split && t.nodes[1].split.status == :incomplete
    # Depth-first, left before right; boundaries offset by the left size.
    outcomes = Dict(() => (status = :complete, cut = 4, loss = 0.0), (1,) => (status = :complete, cut = 2, loss = 0.0),
        (2,) => (status = :complete, cut = 3, loss = 0.0),
        (2, 1) => (status = :complete, cut = 1, loss = 1.0), (2, 2) => (status = :complete, cut = 1, loss = 1.0))
    t = tree(outcomes, Matrix(1.0I, 10, 10), settings(min = 1))
    @test t.calls == [(), (1,), (2,), (2, 1), (2, 2)] && t.boundaries == [2, 4, 7]
    @test [n.path for n in t.nodes] == [(), (1,), (1, 1), (1, 2), (2,), (2, 1), (2, 2)]
    @test [n.depth for n in t.nodes] == [0, 1, 2, 2, 1, 2, 2]
    @test [n.outcome for n in t.nodes][[3, 4, 6, 7]] == [:size_guard, :size_guard, :ratio_rejected, :ratio_rejected]
end

@testset "best_split: raw losses, exact first tie, incomplete and failed searches" begin
    I5 = Matrix(1.0I, 5, 5)
    starts = Dict(k => [copy(I5)] for k in 1:4)                  # extra cut keys are ignored
    # Diagonal input from the identity: every cut costs exactly 0, so the first cut wins.
    r = best_split(Matrix(Diagonal(1.0:5.0)); min_block_size = 2, starts_by_split = starts, solver = SOLVER,
        split_loss = :raw)
    @test r.status == :complete && r.cut == 2 && r.loss == 0 && r.objective == :mask_only_B2
    @test [c.cut for c in r.candidates] == [2, 3] && [c.area for c in r.candidates] == [12, 12]
    @test all(c -> c.fit.objective.lambda == 0 && length(c.fit.restarts) == 1, r.candidates)
    # A huge entry crossing only cut 2 makes that cut's every restart invalid: the best
    # valid cut is returned, but the comparison is incomplete.
    A = copy(I5); A[3, 2] = 1e200
    r = best_split(A; min_block_size = 2, starts_by_split = starts, solver = SOLVER, split_loss = :raw)
    @test r.status == :incomplete && r.failed_cuts == [2] && r.cut == 3 && r.loss == 0
    @test !r.candidates[1].valid && r.candidates[1].fit.status == :all_failed
    A = copy(I5); A[5, 1] = 1e200                                # crosses every legal cut
    r = best_split(A; min_block_size = 2, starts_by_split = starts, solver = SOLVER, split_loss = :raw)
    @test r.status == :all_failed && r.cut === nothing && r.failed_cuts == [2, 3]
    # Input contract, checked before any fit.
    @test_throws ArgumentError best_split(I5; min_block_size = 3, starts_by_split = starts, solver = SOLVER,
        split_loss = :raw)
    @test_throws ArgumentError best_split(I5; min_block_size = 2, starts_by_split = Dict(2 => [I5]), solver = SOLVER,
        split_loss = :raw)
    @test_throws ArgumentError best_split(I5; min_block_size = 2,
        starts_by_split = Dict(2 => [I5], 3 => [I5, I5]), solver = SOLVER, split_loss = :raw)
    flip = Matrix(Diagonal([-1.0, 1, 1, 1, 1]))
    @test_throws ArgumentError best_split(I5; min_block_size = 2, starts_by_split = Dict(2 => [I5], 3 => [flip]),
        solver = SOLVER, split_loss = :raw)                      # determinant -1: not SO(5)
    # A one-pass collection is read once; fits use the snapshot.
    calls = Ref(0)
    lazy = Dict(2 => (begin calls[] += 1; copy(I5) end for _ in 1:1), 3 => [copy(I5)])
    @test best_split(Matrix(Diagonal(1.0:5.0)); min_block_size = 2, starts_by_split = lazy, solver = SOLVER,
        split_loss = :raw).cut == 2
    @test calls[] == 1
end

@testset "best_split: size-normalized comparison (no fits) and zero input" begin
    # n = 25, raw fractions 0.010 at k = 5 and 0.012 at k = 12: loss* = 625/200 * 0.010 =
    # 0.03125 and 625/312 * 0.012 = 0.0240, so the two rules choose different cuts.
    cut(k, raw) = (; cut = k, valid = true, SchurMOReplication.__cut_losses(25, k, raw, 1.0)...)
    cs = [cut(5, 0.010), cut(12, 0.012)]
    @test isapprox(cs[1].normalized_loss, 0.03125) && isapprox(cs[2].normalized_loss, 625 / 312 * 0.012)
    @test SchurMOReplication.__best_cut(cs, :raw).cut == 5 && SchurMOReplication.__best_cut(cs, :size_normalized).cut == 12
    # Zero input: loss* is 0/0, so the published rule throws before any fit; :raw is unchanged.
    starts = Dict(2 => [Matrix(1.0I, 4, 4)])
    @test_throws ArgumentError best_split(zeros(4, 4); min_block_size = 2, starts_by_split = starts, solver = SOLVER,
        split_loss = :size_normalized)
    r = best_split(zeros(4, 4); min_block_size = 2, starts_by_split = starts, solver = SOLVER, split_loss = :raw)
    @test r.cut == 2 && r.loss == 0 && only(r.candidates).normalized_loss === nothing
end

@testset "size-normalized rule through real fits: cut choice, acceptance, extreme scales" begin
    # Strictly lower 4x4 with first-subdiagonal entries 10, 11, 12 (energy 365); the
    # identity start is stationary and keeps one crossing entry per cut (raw 100, 121,
    # 144). loss* = (100, 121, 144) / 365 * (8/3, 2, 8/3) = 0.731, 0.663, 1.052: the
    # published rule picks cut 2 and accepts it at tol 0.7; a raw selector picks cut 1,
    # whose 0.731 rejects.
    A = zeros(4, 4); A[2, 1], A[3, 2], A[4, 3] = 10, 11, 12
    eye(B) = Dict(k => [Matrix(1.0I, size(B)...)] for k in 1:(size(B, 1) - 1))
    r = best_split(A; min_block_size = 1, starts_by_split = eye(A), solver = SOLVER, split_loss = :size_normalized)
    @test r.status == :complete && r.cut == 2 && isapprox(r.loss, 2 * 121 / 365)
    root = blockify(A; min_block_size = 1, max_depth = 1, offblock_tol = 0.7, solver = SOLVER,
        starts_for_node = (p, B) -> eye(B), size_guard = :no_legal_cut, split_loss = :size_normalized).nodes[1]
    @test root.outcome == :split && root.split.cut == 2
    # A raw loss near floatmax (9.6e307 = energy) keeps its finite loss* = 2, and a B*
    # whose energy underflows to zero (input energy 5e-324) is a failed cut.
    P = zeros(6, 6); P[1:3, 4:6] = P[4:6, 1:3] = Matrix(1.0I, 3, 3)
    r = best_split(4e153 * P; min_block_size = 3, starts_by_split = eye(P), solver = SOLVER,
        split_loss = :size_normalized)
    @test r.status == :complete && isapprox(r.loss, 2)
    c = cos(pi / 4)
    r = best_split(Matrix(Diagonal([2e-162, 0])); min_block_size = 1, starts_by_split = Dict(1 => [[c -c; c c]]),
        solver = SOLVER, split_loss = :size_normalized)
    @test r.status == :all_failed && r.loss === nothing && only(r.candidates).fit.status == :ok
end

# Exact module toys: CHAIN_5's T with T[3,2] = 0 is block diagonal 2+3 (blocks with
# spectra {-2,-1} and {0,1,2}); A = Q5 T Q5'. Minimum block size 2 is a toy setting.
const T_MOD = (T = copy(CHAIN_5.T); T[3, 2] = 0; T)
provider(calls) = (path, A_node) -> (push!(calls, path); Dict(k => [Float64.(Q5)] for k in 2:3))
toy(A; tol = 0.005, split_loss = :raw) = blockify(A; min_block_size = 2, max_depth = 2, offblock_tol = tol,
    solver = SOLVER, starts_for_node = provider(Any[]), size_guard = :at_most_one_cut, split_loss)
cross(T, k) = sum(abs2, T[1:k, (k + 1):end]) + sum(abs2, T[(k + 1):end, 1:k])
spectra(T, k) = (sort(real.(eigvals(T[1:k, 1:k]))), sort(real.(eigvals(T[(k + 1):end, (k + 1):end]))))

@testset "blockify: exact 2+3 module toy (either module order)" begin
    @test sum(abs2, T_MOD) == 36
    A = Float64.(Q5 * T_MOD * Q5')
    calls = Any[]
    r = blockify(A; min_block_size = 2, max_depth = 2, offblock_tol = 0.005, solver = SOLVER,
        starts_for_node = provider(calls), size_guard = :at_most_one_cut, split_loss = :raw)
    @test calls == [()]                                          # children (sizes 2 and 3) stop at the size guard
    root = r.nodes[1]
    @test root.outcome == :split && root.split.cut in (2, 3) && root.split.loss <= 1e-10 && r.boundaries == [root.split.cut]
    k = root.split.cut
    @test spectra(r.T, k) in (([-2.0, -1.0], [0.0, 1.0, 2.0]), ([0.0, 1.0, 2.0], [-2.0, -1.0])) ||
          all(isapprox.(vcat(spectra(r.T, k)...), k == 2 ? [-2, -1, 0, 1, 2] : [0, 1, 2, -2, -1]; atol = 1e-8))
    @test norm(r.Q' * r.Q - I) <= 1e-12 && norm(r.Q * r.T * r.Q' - A) <= 1e-12 && cross(r.T, k) <= 1e-10
    @test all(b -> norm(triu(r.T[b, b], 1)) <= 1e-8, r.blocks)  # leaves in lower quasi-triangular form
    @test [n.outcome for n in r.nodes] == [:split, :size_guard, :size_guard] && r.incomplete_nodes == 0
    @test isapprox(abs(r.determinant), 1; atol = 1e-12)
end

@testset "blockify: residual toy (acceptance and a loss upper bound only)" begin
    T = copy(T_MOD); T[3, 2] = 1 // 10                          # weak coupling between the modules
    @test sum(abs2, T) == 3601 // 100                            # Q5 at cut 2: loss 1/100, ratio 1/3601
    A = Float64.(Q5 * T * Q5')
    r = toy(A)
    root = r.nodes[1]
    @test root.outcome == :split && 0 < root.split.loss <= 1 / 100 + 1e-12 && root.ratio < 0.005
    k = root.split.cut
    # The accepted residual is kept, not zeroed: leaf rotations preserve the cross energy.
    @test isapprox(cross(r.T, k), root.split.loss; rtol = 1e-8) && norm(r.Q * r.T * r.Q' - A) <= 1e-12
    # Published rule on the same toy: the node compares and accepts by the chosen cut's
    # loss*, 25/12 times its raw fraction (both cuts of m = 5 have k(m-k) = 6). The
    # selected B* and A share the energy 36.01 up to O(n eps) product rounding.
    root = toy(A; split_loss = :size_normalized).nodes[1]
    c = only(filter(c -> c.cut == root.split.cut, root.split.candidates))
    @test root.outcome == :split && root.ratio == root.split.loss == c.normalized_loss
    @test isapprox(c.normalized_loss, 25 / 12 * c.loss / sum(abs2, A); rtol = 1e-12)
end

@testset "blockify: incomplete comparison counted when its split is rejected" begin
    # Regression case: cut 1 fails the geometry check, cut 2 is valid at loss 10 = the
    # node energy, so ratio 1 rejects.
    A = [0.0 0 -1; 0 0 -2; 1 2 0]
    r = blockify(A; min_block_size = 1, max_depth = 1, offblock_tol = 0.005,
        solver = SolverOptions(max_iterations = 1, orthogonality_tol = 1e-300),
        starts_for_node = (p, B) -> Dict(k => [Matrix(1.0I, 3, 3)] for k in 1:2), size_guard = :at_most_one_cut,
        split_loss = :raw)
    root = r.nodes[1]
    @test root.outcome == :ratio_rejected && root.split.status == :incomplete && root.split.failed_cuts == [1]
    @test r.incomplete_nodes == 1 && r.failed_nodes == 0
end

@testset "blockify: input contract" begin
    A = Float64.(Q5 * T_MOD * Q5')
    kw = (min_block_size = 2, max_depth = 2, offblock_tol = 0.005, solver = SOLVER,
        starts_for_node = provider(Any[]), size_guard = :at_most_one_cut, split_loss = :raw)
    for bad in ((size_guard = :other,), (split_loss = :other,), (offblock_tol = 0.0,), (offblock_tol = NaN,),
                (max_depth = -1,), (min_block_size = 0,))
        @test_throws ArgumentError blockify(A; kw..., bad...)
    end
    @test blockify(A; kw..., offblock_tol = Inf).nodes[1].outcome == :split   # Inf: the full split tree
    @test_throws ArgumentError blockify(A[:, 1:4]; kw...)
    @test_throws ArgumentError blockify(A; kw..., starts_for_node = (p, B) -> [Float64.(Q5)])   # not a dictionary
    @test_throws UndefKeywordError blockify(A; min_block_size = 2, max_depth = 2, offblock_tol = 0.005,
        solver = SOLVER, starts_for_node = provider(Any[]))
end
