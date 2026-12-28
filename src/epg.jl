# Raw EPG connectivity from the hemibrain v1.2 export cited in Appendix F of
# arXiv:2612.02840v1. An experiment-data operation, separate from the numerical kernels.
# Provenance, checksums, and verified counts: README.md, "EPG connectivity data".

# EPG instance labels in the ring order of the connconstr teacher script of Beiran and
# Litwin-Kumar (commit f5f397b88f8dd5c2a5c13558ce6039194a284586, teacher-script
# lines 471-477), which builds 16 ring groups; each group was verified to be exactly
# one of these labels, with no label split. Only the group order is used here: the
# script's order within a group depends on its sort implementation and is
# unresolved, so the groups form a weak order.
const EPG_SOURCE_RING_LABELS = [
    "EPG(PB08)_R1", "EPG(PB08)_L1", "EPG(PB08)_R8", "EPG(PB08)_L2",
    "EPG(PB08)_R7", "EPG(PB08)_L3", "EPG(PB08)_R6", "EPG(PB08)_L4",
    "EPG(PB08)_R5", "EPG(PB08)_L5", "EPG(PB08)_R4", "EPG(PB08)_L6",
    "EPG(PB08)_R3", "EPG(PB08)_L7", "EPG(PB08)_R2", "EPG(PB08)_L8",
]

# SHA256 of the verified export files (README.md, "EPG connectivity data").
const EPG_EXPORT_SHA256 = (
    neurons = "d07c1cac648c12d8135786996ac55de5a2b63d605cd6a24c5ce366224172c825",
    connections = "1b954eb5b73e8ca8a650323e2a41a079b12d6fb2e92e3b5127f727785741742e",
)

"""
    EPGRawData

Raw EPG-to-EPG connectivity, unscaled:

  - `body_ids::Vector{UInt64}`: hemibrain body IDs in ascending numeric order. This
    storage order is a documented convention, not anatomy;
  - `instances`: their instance labels;
  - `ring_groups`: each neuron's position (1-16) in the teacher script's ring order
    of its instance label (`EPG_SOURCE_RING_LABELS`). This is an anatomical weak order:
    order within a group is unresolved, and no claim is made about the paper's
    within-group order;
  - `weights[target, source]`: synapse counts (`Int64`), in `body_ids` order;
  - `synapses`, `nonzero_pairs`, `self_loops`: summary counts for validation.
"""
struct EPGRawData
    body_ids::Vector{UInt64}
    instances::Vector{String}
    ring_groups::Vector{Int}
    weights::Matrix{Int64}
    synapses::Int64
    nonzero_pairs::Int
    self_loops::Int
end

"""
    verify_epg_export(neurons_csv, connections_csv)

Check the SHA256 of both export files against the verified values recorded in
`README.md` ("EPG connectivity data"); throws `ArgumentError` on a mismatch, returns
`true`.
"""
function verify_epg_export(neurons_csv, connections_csv)
    for (path, expected) in ((neurons_csv, EPG_EXPORT_SHA256.neurons),
            (connections_csv, EPG_EXPORT_SHA256.connections))
        actual = open(path) do io
            bytes2hex(SHA.sha256(io))
        end
        actual == expected || throw(ArgumentError(
            "SHA256 mismatch for $path: got $actual, expected $expected"))
    end
    return true
end

"""
    load_epg_raw(neurons_csv, connections_csv)

Load the EPG subset (`type == "EPG"` exactly; the teacher script's substring
selector would also include four `EPGt` cells) from the hemibrain export files
`traced-neurons.csv` and `traced-total-connections.csv`, using CSV.jl. The
connection table is streamed with `CSV.Rows`. Keeps raw synapse counts and
applies no normalization. Self-loops stay on the diagonal and are counted.

Throws `ArgumentError` in these cases:

  - the column names are unexpected;
  - an EPG row has no instance label;
  - an instance label is outside the 16 ring labels;
  - a synapse count between two selected cells is negative;
  - a directed pair among the selected cells is duplicated.

Malformed rows raise CSV.jl's `CSV.ParseError` (strict parsing). Use
`verify_epg_export` to check the files against the recorded checksums.
"""
function load_epg_raw(neurons_csv, connections_csv)
    body_ids, instances = __read_epg_neurons(neurons_csv)
    isempty(body_ids) && throw(ArgumentError("no neurons with type EPG in $neurons_csv"))
    order = sortperm(body_ids)
    body_ids = body_ids[order]
    instances = instances[order]
    ring_groups = Vector{Int}(undef, length(instances))
    for (k, label) in enumerate(instances)
        group = findfirst(==(label), EPG_SOURCE_RING_LABELS)
        group === nothing && throw(ArgumentError(
            "EPG instance label $(repr(label)) is not one of the 16 source ring labels"))
        ring_groups[k] = group
    end
    weights = __read_epg_connections(connections_csv, body_ids)
    nonzero_pairs = count(!iszero, weights)
    self_loops = count(k -> !iszero(weights[k, k]), axes(weights, 1))
    return EPGRawData(body_ids, instances, ring_groups, weights, sum(weights),
        nonzero_pairs, self_loops)
end

function __expect_columns(path, expected)
    names = collect(propertynames(CSV.File(path; limit = 0)))
    names == expected || throw(ArgumentError(
        "unexpected columns in $path: $names, expected $expected"))
    return nothing
end

function __read_epg_neurons(path)
    __expect_columns(path, [:bodyId, :type, :instance])
    body_ids = UInt64[]
    instances = String[]
    for row in CSV.Rows(path; types = [UInt64, String, String], strict = true)
        # CSV.jl reads an empty numeric field as `missing`; the ID is required on
        # every row. Missing type or instance is allowed on unselected neurons.
        ismissing(row.bodyId) && throw(ArgumentError("a neuron row in $path has no bodyId"))
        cell_type = row.type
        (ismissing(cell_type) || cell_type != "EPG") && continue
        instance = row.instance
        ismissing(instance) && throw(ArgumentError(
            "EPG neuron $(row.bodyId) in $path has no instance label"))
        push!(body_ids, row.bodyId)
        push!(instances, String(instance))
    end
    allunique(body_ids) || throw(ArgumentError("duplicate EPG body IDs in $path"))
    return body_ids, instances
end

# Streams the connection table; only pairs with both ends selected are kept.
function __read_epg_connections(path, body_ids)
    __expect_columns(path, [:bodyId_pre, :bodyId_post, :weight])
    index = Dict(id => k for (k, id) in enumerate(body_ids))
    n = length(body_ids)
    weights = zeros(Int64, n, n)
    seen = Set{Tuple{Int, Int}}()
    for row in CSV.Rows(path; types = [UInt64, UInt64, Int64], strict = true,
            reusebuffer = true)
        # Required numeric fields are checked on every row, before filtering, so a
        # blank field is rejected rather than silently dropped.
        pre, post, weight = row.bodyId_pre, row.bodyId_post, row.weight
        (ismissing(pre) || ismissing(post) || ismissing(weight)) && throw(ArgumentError(
            "a connection row in $path has a blank bodyId_pre, bodyId_post, or weight"))
        source = get(index, pre, 0)
        target = get(index, post, 0)
        (source == 0 || target == 0) && continue
        weight >= 0 || throw(ArgumentError(
            "negative synapse count $weight for $(row.bodyId_pre) -> $(row.bodyId_post)"))
        (target, source) in seen && throw(ArgumentError(
            "duplicate directed pair $(row.bodyId_pre) -> $(row.bodyId_post) in $path"))
        push!(seen, (target, source))
        weights[target, source] = weight
    end
    return weights
end
