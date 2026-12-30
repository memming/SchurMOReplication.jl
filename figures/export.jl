# Run with the Usage example loaded by the Makefile. All outputs stay in .tmp.
using TOML

rows(X) = collect.(eachrow(X))

function export_chain(path, fit, reference)
    A, mask, weight = fit.objective.A, fit.objective.mask, fit.objective.lambda
    r = selected_restart(fit)
    @assert !isnothing(r) && r.valid && !(:time_cap in r.stop)
    @assert weight == 0.5 && mask == chain_mask(size(A, 1))
    baseline = lower_schur(A)
    outside = iszero.(reference)
    offchain(T) = sum(abs2, T[outside]) / sum(abs2, T)

    # fit_motif stores endpoints. Replay the selected start with increasing
    # caps to get actual iterates without changing the optimizer.
    steps = 0:r.iterations
    bases = [r.start]
    matrices = [r.start' * A * r.start]
    for k in Iterators.drop(steps, 1)
        solver = SolverOptions(; max_iterations = k, max_time = fit.solver.max_time)
        step = selected_restart(fit_motif(A, mask; lambda = weight, starts = [r.start], solver))
        @assert !isnothing(step) && step.valid && step.iterations == k && !(:time_cap in step.stop)
        push!(bases, step.Q)
        push!(matrices, step.T)
    end
    @assert last(bases) == r.Q && last(matrices) == r.T

    # Use the package masks themselves for the small schematic comparisons.
    m = 6
    data = Dict(
        "input" => rows(A), "reference" => rows(reference),
        "schur" => rows(baseline.T), "schur_basis" => rows(baseline.Q),
        "basis" => rows.(bases), "iterate" => rows.(matrices),
        "outside" => offchain.(matrices), "weight" => weight,
        "selected" => r.index, "loss" => [s.losses.total for s in fit.restarts],
        "valid" => [s.valid for s in fit.restarts], "starts" => length(fit.restarts),
        "shares" => offchain.([A, baseline.T, r.T]),
        "scores" => [motif_score(T, reference) for T in (A, baseline.T, r.T)],
        "chain" => rows(chain_mask(m)), "band" => rows(band_mask(m, 2)),
        "split" => rows(SchurMOReplication.__split_mask(m, div(m, 2))),
    )
    open(io -> TOML.print(io, data; sorted = true), path, "w")
    @info "README chain" VERSION pathof(SchurMOReplication) r.index r.iterations r.stop r.losses data["shares"]
end

export_chain(only(ARGS), fit, T_true)
