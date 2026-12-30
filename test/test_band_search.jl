using SchurMOReplication
using Test
using LinearAlgebra
using Random

include("five_by_five_fixtures.jl")

# Scripted controller: `works[beta]` decides each width; `calls` records the order.
function scripted(works)
    calls = Int[]
    evaluate(beta) = (push!(calls, beta); (; works = works[beta]))
    return evaluate, calls
end
trace(works, beta_min, beta_max, traversal) = begin
    evaluate, calls = scripted(works)
    t = SchurMOReplication.__band_trace(evaluate, beta_min, beta_max, traversal)
    (; t..., calls, betas = [e.beta for e in t.evaluations], phases = [e.phase for e in t.evaluations])
end

@testset "controller: scripted Algorithm 1 traces" begin
    # Monotone threshold at 3: doubling 1, 2, 4, then bisection at 3.
    t = trace(Dict(b => b >= 3 for b in 1:8), 1, 8, :source_trace)
    @test t.hi == 3 && t.betas == t.calls == [1, 2, 4, 3]
    @test t.phases == [:warmup, :warmup, :warmup, :bisection]
    # Odd bracket (lo 3, hi 6): the midpoint is floor((hi + lo) / 2) = 4.
    @test trace(Dict(b => b >= 4 for b in 1:8), 3, 8, :source_trace).betas == [3, 6, 4]
    @test [(e.lo_before, e.hi_before, e.lo_after, e.hi_after) for e in t.evaluations] ==
          [(0, nothing, 1, nothing), (1, nothing, 2, nothing), (2, nothing, 2, 4), (2, 4, 2, 3)]
    # Doubling skips beta_max = 3: the literal trace fails without testing it; the
    # repaired trace evaluates it once as the upper endpoint.
    only3 = Dict(1 => false, 2 => false, 3 => true)
    @test trace(only3, 1, 3, :source_trace).hi === nothing && trace(only3, 1, 3, :source_trace).betas == [1, 2]
    r = trace(only3, 1, 3, :boundary_repaired)
    @test r.hi == 3 && r.betas == [1, 2, 3] && r.phases == [:warmup, :warmup, :upper_endpoint]
    r = trace(Dict(1 => false, 2 => false, 3 => false), 1, 3, :boundary_repaired)
    @test r.hi === nothing && r.betas == [1, 2, 3] && r.evaluations[end].lo_after == 3
    # Doubling lands exactly on beta_max: no extra upper-endpoint evaluation.
    @test trace(Dict(b => false for b in 1:4), 1, 4, :boundary_repaired).betas == [1, 2, 4]
    # Nonunit beta_min succeeding at once: the literal sentinel lo = 0 queries below
    # beta_min; the repaired sentinel beta_min - 1 stops immediately.
    all_work = Dict(b => true for b in 1:8)
    t = trace(all_work, 4, 8, :source_trace)
    @test t.hi == 1 && t.betas == [4, 2, 1] && t.evaluations[1].lo_before == 0
    r = trace(all_work, 4, 8, :boundary_repaired)
    @test r.hi == 4 && r.betas == [4] && r.evaluations[1].lo_before == 3
    # Nonmonotone decisions: width 3 works but is never visited; the result is the
    # searched successful width 8, not a minimal one.
    t = trace(Dict(1 => false, 2 => false, 3 => true, 4 => false, 5 => false, 6 => false, 7 => false, 8 => true),
        1, 8, :source_trace)
    @test t.hi == 8 && t.betas == [1, 2, 4, 8, 6, 7]
    @test_throws ArgumentError SchurMOReplication.__band_trace(identity, 1, 2, :other)
end

@testset "controller: invariants over every scripted map (n <= 7)" begin
    for n in 2:7, beta_min in 1:(n - 1), beta_max in beta_min:(n - 1), traversal in (:source_trace, :boundary_repaired)
        required = traversal == :source_trace ? (1:beta_max) : (beta_min:beta_max)
        returnable = SchurMOReplication.__band_returnable_widths(beta_min, beta_max, traversal)
        for bits in 0:(2^beta_max - 1)
            works = Dict(b => isodd(bits >> (b - 1)) for b in 1:beta_max)
            t = trace(works, beta_min, beta_max, traversal)
            ok = allunique(t.betas) && all(in(required), t.betas) && t.betas == t.calls &&
                 t.betas[1] == beta_min &&
                 all(i -> t.evaluations[i].lo_after == t.evaluations[i + 1].lo_before &&
                              t.evaluations[i].hi_after === t.evaluations[i + 1].hi_before,
                     1:(length(t.evaluations) - 1)) &&
                 all(e -> e.works == works[e.beta] &&
                              (e.works ? e.hi_after == e.beta : e.lo_after == e.beta), t.evaluations)
            # No decision map returns a width outside the returnable set. With beta_min = 1
            # the literal warm-up visits only powers of two and bisection only other widths,
            # so per-phase restart counts are per-width counts.
            ok &= t.hi === nothing || t.hi in returnable
            traversal == :source_trace && beta_min == 1 &&
                (ok &= all(e -> ispow2(e.beta) == (e.phase == :warmup), t.evaluations))
            if t.hi === nothing
                ok &= !any(e -> e.works, t.evaluations)
                traversal == :boundary_repaired && (ok &= beta_max in t.betas)
            else
                # Final bracket is tight: hi works, and hi - 1 is the sentinel or a visited failure.
                last = t.evaluations[end]
                ok &= works[t.hi] && last.hi_after == t.hi && last.hi_after - last.lo_after == 1 &&
                      (last.lo_after == first(required) - 1 || (last.lo_after in t.betas && !works[last.lo_after]))
            end
            ok || @test ok
        end
    end
    @test true
end

@testset "controller: widths the literal trace never returns" begin
    # beta_min = 1, beta_max = floor(n / 2): the literal trace returns at most
    # 2^floor(log2(beta_max)), so at n = 25 widths 9-12 are never returned.
    @test SchurMOReplication.__band_returnable_widths(1, 12, :source_trace) == 1:8
    @test [maximum(SchurMOReplication.__band_returnable_widths(1, fld(n, 2), :source_trace)) for n in (10, 25, 50, 75, 100)] ==
          [4, 8, 16, 32, 32]
    @test SchurMOReplication.__band_returnable_widths(1, 12, :boundary_repaired) == 1:12
    # Only widths >= 10 work at n = 25: the search fails explicitly, with no width.
    t = trace(Dict(b => b >= 10 for b in 1:12), 1, 12, :source_trace)
    @test t.hi === nothing && t.betas == [1, 2, 4, 8]
end

@testset "band_score_loss_tol: the loss test is the band-score test at lambda 1/2" begin
    # The banded loss at weight 1/2 is half the energy outside the band, so at any
    # orthogonal basis it equals the threshold for the score that basis attains.
    rng = Xoshiro(20261225)
    A = randn(rng, 7, 7)
    Q = Matrix(qr(randn(rng, 7, 7)).Q)
    T = Q' * A * Q
    energy = sum(abs2, A)
    for beta in 1:6
        score = sum(abs2(T[i, j]) for i in 1:7, j in 1:7 if 0 <= i - j <= beta) / energy
        # Roundoff bound for sums of N = 49 squares: 8 N eps times the energy.
        @test abs(motif_losses(A, band_mask(7, beta), 0.5, Q).total - band_score_loss_tol(A, score)) <=
              8 * 49 * eps() * energy
    end
    # Bitwise the loss threshold at weight 1/2, (1/2) * (1 - score) * norm(A)^2.
    @test band_score_loss_tol(A, 0.995) === 0.5 * (1 - 0.995) * sum(abs2, A)
    @test_throws ArgumentError band_score_loss_tol(zeros(2, 2), 0.995)    # no band score at zero energy
end

@testset "width outcome and search status" begin
    rec(valid, total) = (; valid, losses = (; total))
    records = [rec(true, 0.5), rec(true, 0.25), rec(false, 0.0), rec(true, 0.2500000001)]
    @test SchurMOReplication.__band_outcome(records, 0.25, 1) == (works = true, success_count = 1, valid_count = 3, successful_restarts = [2])
    @test SchurMOReplication.__band_outcome(records, 0.25, 2).works == false            # equality counts once; invalid never
    @test SchurMOReplication.__band_outcome(records, 0.5, 3) == (works = true, success_count = 3, valid_count = 3, successful_restarts = [1, 2, 4])
    @test SchurMOReplication.__band_outcome([rec(false, 0.0)], 1.0, 1) == (works = false, success_count = 0, valid_count = 0, successful_restarts = Int[])
    # A custom test runs exactly once per valid record, in order.
    seen = []
    custom(beta, r) = (push!(seen, (beta, r)); r.losses.total > 0.25)
    @test SchurMOReplication.__band_outcome(records, 0.0, 2, custom, 7) ==
          (works = true, success_count = 2, valid_count = 3, successful_restarts = [1, 4])
    @test seen == [(7, records[k]) for k in (1, 2, 4)]
    e(valid_count) = (; valid_count)
    @test SchurMOReplication.__band_status(3, [e(0), e(2)]) == :ok
    @test SchurMOReplication.__band_status(nothing, [e(0), e(1)]) == :search_failed
    @test SchurMOReplication.__band_status(nothing, [e(0), e(0)]) == :all_failed
end

@testset "band_search: validation before any fit" begin
    A = Float64.(CHAIN_5.A)
    Q = Float64.(Q5)
    starts = Dict(b => [Q] for b in 1:4)
    args = (beta_min = 1, beta_max = 4, loss_tol = 1e-10, lambda = 0.5, solver = SolverOptions(max_iterations = 50),
        starts_by_width = starts, require_successes = 1, traversal = :source_trace)
    search(; kw...) = band_search(A; args..., kw...)
    @test_throws ArgumentError band_search(A[:, 1:4]; args...)
    @test_throws ArgumentError band_search(fill(1.0, 1, 1); args..., beta_min = 1, beta_max = 1)
    @test_throws ArgumentError search(beta_min = 0)
    @test_throws ArgumentError search(beta_min = 3, beta_max = 2)
    @test_throws ArgumentError search(beta_max = 5)
    for tol in (-1e-10, NaN, Inf)
        @test_throws ArgumentError search(loss_tol = tol)
    end
    @test_throws ArgumentError search(traversal = :other)
    @test_throws ArgumentError search(lambda = 1.5)
    @test_throws ArgumentError search(require_successes = 0)
    @test_throws ArgumentError search(require_successes = 2)
    @test_throws ArgumentError search(starts_by_width = Dict(b => [Q] for b in 2:4))        # source needs width 1
    @test_throws UndefKeywordError band_search(A; beta_min = 1, beta_max = 4, loss_tol = 1e-10, lambda = 0.5,
        solver = SolverOptions(), starts_by_width = starts, require_successes = 1)
    # A bad start at width 3 is rejected although this search would succeed at
    # width 1 and never visit width 3: validation is upfront, not lazy.
    bad = Dict(1 => [Q], 2 => [Q], 3 => [2 * Q], 4 => [Q])
    @test_throws ArgumentError search(starts_by_width = bad)
    @test_throws ArgumentError search(starts_by_width = Dict(1 => [Q], 2 => [Q], 3 => [Q * Diagonal([-1, 1, 1, 1, 1])], 4 => [Q]))
    # Extra keys are ignored without validation; repaired needs only beta_min:beta_max.
    extra = merge(starts, Dict(0 => [zeros(2, 2)], 99 => ["not a basis"]))
    @test search(starts_by_width = extra).status == :ok
    @test search(beta_min = 2, traversal = :boundary_repaired, starts_by_width = Dict(b => [Q] for b in 2:4)).status == :ok
end

@testset "band_search: restart counts per width" begin
    # BAND_5's T plus a third subdiagonal (T[4, 1] = 1, T[5, 2] = -2): exact width 3 at
    # Q5. Widths 1 and 2 fail from their starts; widths 3 and 4 include Q5. The literal
    # trace brackets at 1, 2, 4 with 2 starts each and bisects at 3 with 5.
    T3 = copy(BAND_5.T)
    T3[4, 1], T3[5, 2] = 1, -2
    A = Float64.(Q5 * T3 * Q5')
    G(i, j) = Float64.(Q5 * givens5(i, j))
    two = [G(1, 5), G(2, 4)]
    starts = Dict(1 => two, 2 => two, 3 => [Float64.(Q5), G(1, 5), G(2, 4), G(1, 3), G(3, 5)], 4 => [Float64.(Q5), G(1, 5)])
    args = (beta_min = 1, beta_max = 4, loss_tol = 1e-10, lambda = 0.5, solver = SolverOptions(max_iterations = 50),
        starts_by_width = starts, traversal = :source_trace)
    r = band_search(A; args..., require_successes = 1)
    @test r.status == :ok && r.beta == 3 && [e.beta for e in r.evaluations] == [1, 2, 4, 3]
    @test all(e -> [x.start for x in e.fit.restarts] == starts[e.beta], r.evaluations)
    @test r.settings.restarts === nothing && r.settings.restarts_by_width == Dict("1" => 2, "2" => 2, "3" => 5, "4" => 2)
    @test_throws ArgumentError band_search(A; args..., require_successes = 3)    # above the smallest count, 2
    five = starts[3]                                                            # the smallest count at width 3
    @test_throws ArgumentError band_search(A; args..., starts_by_width = Dict(1 => five, 2 => five, 3 => two, 4 => five),
        require_successes = 3)
end

@testset "band_search: score threshold, required successes, n = 25 phases" begin
    # Identity and the rotation S are exact stationary points of this 3x3 input at width 1:
    # T = A has loss 1/2 (the upper entry); S moves it below the diagonal, loss 0.
    A = [0.0 1 0; 0 0 0; 0 0 15]
    I3, S = Matrix(1.0I, 3, 3), [0.0 -1 0; 1 0 0; 0 0 1]
    args = (beta_min = 1, beta_max = 1, lambda = 0.5, solver = SolverOptions(max_iterations = 50), traversal = :source_trace)
    # The score threshold through the public search: 0.5 <= (1/2)(0.005)(226) = 0.565.
    r = band_search(A; args..., loss_tol = band_score_loss_tol(A, 0.995), starts_by_width = Dict(1 => [I3]),
        require_successes = 1)
    @test r.status == :ok && isapprox(r.settings.loss_tol, 0.565) && selected_restart(r.fit).losses.total == 0.5
    # Two valid endpoints, one below loss_tol = 0.25: two required successes fail the width.
    r = band_search(A; args..., loss_tol = 0.25, starts_by_width = Dict(1 => [I3, S]), require_successes = 2)
    e = only(r.evaluations)
    @test r.status == :search_failed && e.success_count == 1 && e.valid_count == 2
    # n = 25, one entry at (8, 1): the identity is stationary, so widths below 7 fail and
    # 7 or more work. The search brackets at 1, 2, 4, 8 (2 starts) and bisects at the even
    # width 6 and at 7 (5 starts); widths 9-12 are never returnable.
    B = zeros(25, 25)
    B[8, 1] = 1
    r = band_search(B; beta_min = 1, beta_max = 12, loss_tol = band_score_loss_tol(B, 0.995), lambda = 0.5,
        solver = SolverOptions(max_iterations = 50), require_successes = 1, traversal = :source_trace,
        starts_by_width = Dict(w => [Matrix(1.0I, 25, 25) for _ in 1:(ispow2(w) ? 2 : 5)] for w in 1:12))
    @test r.status == :ok && r.beta == 7
    @test [(e.beta, e.phase, length(e.fit.restarts)) for e in r.evaluations] ==
          [(1, :warmup, 2), (2, :warmup, 2), (4, :warmup, 2), (8, :warmup, 2), (6, :bisection, 5), (7, :bisection, 5)]
    @test r.settings.returnable_widths == 1:8
    # An optional success test replaces the loss test on the same fits: a predicate equal to
    # the loss test reproduces the default search exactly; a predicate on the width alone
    # (works from width 3) moves the accepted width without changing any fit.
    loss_test = band_score_loss_tol(B, 0.995)
    same = band_search(B; beta_min = 1, beta_max = 12, loss_tol = loss_test, lambda = 0.5,
        solver = SolverOptions(max_iterations = 50), require_successes = 1, traversal = :source_trace,
        starts_by_width = Dict(w => [Matrix(1.0I, 25, 25) for _ in 1:(ispow2(w) ? 2 : 5)] for w in 1:12),
        succeeds = (beta, rec) -> rec.losses.total <= loss_test)
    @test same.beta == r.beta && [(e.beta, e.success_count) for e in same.evaluations] ==
          [(e.beta, e.success_count) for e in r.evaluations]
    seen = Int[]
    by_width = band_search(B; beta_min = 1, beta_max = 12, loss_tol = loss_test, lambda = 0.5,
        solver = SolverOptions(max_iterations = 50), require_successes = 1, traversal = :source_trace,
        starts_by_width = Dict(w => [Matrix(1.0I, 25, 25) for _ in 1:(ispow2(w) ? 2 : 5)] for w in 1:12),
        succeeds = (beta, rec) -> (push!(seen, beta); beta >= 3))
    @test by_width.beta == 3 && [e.beta for e in by_width.evaluations] == [1, 2, 4, 3] &&
          seen == [1, 1, 2, 2, 4, 4, 3, 3, 3, 3, 3]
    # Distinct starts per restart, so every record is identifiable: the predicate receives
    # each valid record of each visited width once, in order, as that restart's own record,
    # and a loss-equivalent predicate reproduces the default search exactly.
    rng = Xoshiro(20261225)
    distinct = Dict(w => [rand(rng, SchurMOReplication.Manifolds.Rotations(25)) for _ in 1:(ispow2(w) ? 2 : 5)] for w in 1:12)
    args25 = (beta_min = 1, beta_max = 12, loss_tol = loss_test, lambda = 0.5, solver = SolverOptions(max_iterations = 50),
        require_successes = 1, traversal = :source_trace, starts_by_width = distinct)
    default = band_search(B; args25...)
    records = []
    custom = band_search(B; args25..., succeeds = (beta, rec) -> (push!(records, (beta, rec)); rec.losses.total <= loss_test))
    @test custom.beta == default.beta && [(e.beta, e.success_count, [r.losses.total for r in e.fit.restarts])
        for e in custom.evaluations] == [(e.beta, e.success_count, [r.losses.total for r in e.fit.restarts]) for e in default.evaluations]
    @test [(b, r.index) for (b, r) in records] == [(e.beta, r.index) for e in custom.evaluations for r in e.fit.restarts if r.valid]
    @test all(((b, r),) -> r.start == distinct[b][r.index] &&
        r === only(e for e in custom.evaluations if e.beta == b).fit.restarts[r.index], records)
    @test allunique([(b, r.start) for (b, r) in records])   # the restarts of a width differ
end

@testset "band_search: exact witnesses and wrapper smoke" begin
    # Exact certificates at Q5 (rational arithmetic), separate from any fit. BAND_5's
    # width-1 value is at Q5 only; it is not an impossibility certificate for other bases.
    @test motif_losses(CHAIN_5.A, Rational{Int}.(band_mask(5, 1)), 1 // 2, Q5).total == 0
    @test motif_losses(BAND_5.A, Rational{Int}.(band_mask(5, 2)), 1 // 2, Q5).total == 0
    @test motif_losses(BAND_5.A, Rational{Int}.(band_mask(5, 1)), 1 // 2, Q5).total == 3
    Q = Float64.(Q5)
    solver = SolverOptions(max_iterations = 50)
    rng_before = copy(Random.default_rng())
    starts = Dict(b => [copy(Q)] for b in 1:4)
    snapshot = deepcopy(starts)
    # CHAIN_5, literal trace from beta_min = 1: one evaluation, width 1.
    r = band_search(Float64.(CHAIN_5.A); beta_min = 1, beta_max = 4, loss_tol = 1e-10, lambda = 0.5, solver,
        starts_by_width = starts, require_successes = 1, traversal = :source_trace)
    @test r.status == :ok && r.beta == 1 && length(r.evaluations) == 1
    e = only(r.evaluations)
    @test e.phase == :warmup && (e.lo_before, e.hi_before, e.lo_after, e.hi_after) == (0, nothing, 0, 1)
    @test e.works && e.success_count == 1 && e.valid_count == 1 && r.fit === e.fit
    @test selected_restart(r.fit).losses.total <= 1e-10 && r.fit.objective.mask == band_mask(5, 1)
    @test r.settings.traversal == :source_trace && r.settings.required_widths == 1:4 &&
          r.settings.loss_tol == 1e-10 && r.settings.require_successes == 1 && r.settings.restarts == 1 &&
          r.settings.restarts_by_width == Dict(string(b) => 1 for b in 1:4) && isapprox(r.settings.frobenius_squared, 40)
    # BAND_5, repaired trace from beta_min = 2 (width 1 is never evaluated): width 2.
    r = band_search(Float64.(BAND_5.A); beta_min = 2, beta_max = 4, loss_tol = 1e-10, lambda = 0.5, solver,
        starts_by_width = starts, require_successes = 1, traversal = :boundary_repaired)
    @test r.status == :ok && r.beta == 2 && [x.beta for x in r.evaluations] == [2]
    @test only(r.evaluations).lo_before == 1 && r.fit.objective.mask == band_mask(5, 2)
    @test r.settings.required_widths == 2:4 && isapprox(r.settings.frobenius_squared, 46)
    @test copy(Random.default_rng()) == rng_before && starts == snapshot
    # Pre-solve snapshot: a length-known lazy generator yielding I, then J on a second
    # pass, is iterated once, and the fit starts from the validated I.
    calls = Ref(0)
    next_basis() = (calls[] += 1; calls[] == 1 ? Matrix(1.0I, 2, 2) : [0.0 -1.0; 1.0 0.0])
    r = band_search([1.0 0.0; 0.0 2.0]; beta_min = 1, beta_max = 1, loss_tol = 1e-10, lambda = 0.5,
        solver = SolverOptions(max_iterations = 10), starts_by_width = Dict(1 => (next_basis() for _ in 1:1)),
        require_successes = 1, traversal = :source_trace)
    @test calls[] == 1 && only(r.fit.restarts).start == Matrix(1.0I, 2, 2) &&
          selected_restart(r.fit).Q == Matrix(1.0I, 2, 2)
    # Real input with a complex pair: every SO(2) rotation commutes with A, so T = A
    # and the real Schur penalty is 1 at every basis; at the full width beta = 1 (zero
    # mask) the combined loss is 1/2. With loss_tol 1/4 the search fails with a valid
    # endpoint: no automatic full-width success, and not all_failed.
    J = [0.0 -1.0; 1.0 0.0]
    @test motif_losses(J, band_mask(2, 1), 0.5, Matrix(1.0I, 2, 2)).total == 0.5
    for traversal in (:source_trace, :boundary_repaired)
        r = band_search(J; beta_min = 1, beta_max = 1, loss_tol = 0.25, lambda = 0.5, solver,
            starts_by_width = Dict(1 => [Matrix(1.0I, 2, 2)]), require_successes = 1, traversal)
        e = only(r.evaluations)
        @test r.status == :search_failed && r.beta === nothing && r.fit === nothing
        @test !e.works && e.valid_count == 1 && e.success_count == 0 && e.lo_after == 1 && e.hi_after === nothing
        @test isapprox(selected_restart(e.fit).losses.total, 0.5)
    end
    # Inputs whose squared norm overflows their own type (Int64 wraps; Float32 entries
    # of 2e19 square past floatmax(Float32)): settings report the Float64 value.
    # Diagonal A, so the identity is a zero-loss fit.
    for (huge, expected) in ((Int64[4_000_000_000 0; 0 4_000_000_000], 3.2e19),
                             (Float32[2f19 0; 0 2f19], 2 * Float64(2f19)^2))
        r = band_search(huge; beta_min = 1, beta_max = 1, loss_tol = 1e-10, lambda = 0.5, solver,
            starts_by_width = Dict(1 => [Matrix(1.0I, 2, 2)]), require_successes = 1, traversal = :source_trace)
        @test r.status == :ok && r.settings.frobenius_squared == expected && isfinite(expected)
    end
end

@testset "band_search: a generator that refills one buffer keeps its distinct starts" begin
    A = [0.0 1; 0 0]
    bases = ([1.0 0; 0 1], [0.0 -1; 1 0])
    buffer = zeros(2, 2)
    search(starts) = band_search(A; beta_min = 1, beta_max = 1, lambda = 0.5, loss_tol = 0.25,
        starts_by_width = Dict(1 => starts), require_successes = 2, traversal = :source_trace,
        solver = SolverOptions(max_iterations = 5))
    for starts in (collect(bases), (copyto!(buffer, Q) for Q in bases))
        b = search(starts)
        e = only(b.evaluations)
        @test b.status == :search_failed && e.success_count == 1
        @test [r.start for r in e.fit.restarts] == collect(bases)
        @test [r.losses.total for r in e.fit.restarts] == [0.5, 0.0]
    end
    # An invalid first start is still rejected after a valid one overwrites the buffer.
    @test_throws ArgumentError search(copyto!(buffer, Q) for Q in ([1.0 0; 0 2], bases[1]))
end

@testset "band_search: the passing restarts are reported when the selected one fails" begin
    A, truth = [0.0 0; 0 1], [1.0 0; 0 0]
    search(; kwargs...) = band_search(A; beta_min = 1, beta_max = 1, lambda = 0.5,
        loss_tol = band_score_loss_tol(A, 0.995), starts_by_width = Dict(1 => [[1.0 0; 0 1], [0.0 -1; 1 0]]),
        require_successes = 1, traversal = :source_trace, solver = SolverOptions(max_iterations = 5), kwargs...)
    b = search(succeeds = (beta, r) -> motif_score(r.T, truth) >= 0.995)
    @test b.status == :ok && b.fit.selected == 1        # both losses are zero; ties go to the first
    @test only(b.evaluations).successful_restarts == [2]
    @test only(search().evaluations).successful_restarts == [1, 2]
end
