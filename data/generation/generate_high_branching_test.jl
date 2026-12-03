# Generate controlled higher-functionality copolymer architectures and RPA spinodal labels.
# Exports paired MAT graph arrays (.mat), block metadata (.yml), and generation summaries
# for 5-arm stars (m=5, d=5), 6-block 5-branch chains (m=6, d=5), and 6-arm stars (m=6, d=6).

using Pkg; Pkg.activate(@__DIR__)
using Roots
using Optim
using Polymer
using PolymerArchitecture
include(joinpath(@__DIR__, "rpa", "ExtractedPolyorderRPA.jl"))
using .ExtractedPolyorderRPA: RPA
using Random, Statistics, Graphs
using LinearAlgebra
using YAML
using MAT

BLAS.set_num_threads(1)

# Define the three controlled higher-functionality tree templates in 1-based vertex coordinates.
const TOPOLOGY_SPECS = [
    (
        group_key = "5arm_star",
        topo_label = "Star_5arm_d5",
        block_count = 5,
        max_degree = 5,
        base_edges = [(1, 2), (1, 3), (1, 4), (1, 5), (1, 6)],
    ),
    (
        group_key = "6block_5branch",
        topo_label = "Branched_6blocks_d5",
        block_count = 6,
        max_degree = 5,
        base_edges = [(1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (2, 7)],
    ),
    (
        group_key = "6arm_star",
        topo_label = "Star_6arm_d6",
        block_count = 6,
        max_degree = 6,
        base_edges = [(1, 2), (1, 3), (1, 4), (1, 5), (1, 6), (1, 7)],
    ),
]

# Look up an optional CLI flag value or fall back to its default.
function option(name::String, default::String)
    i = findfirst(==(name), ARGS)
    isnothing(i) && return default
    i < length(ARGS) || error("Missing value for $name")
    return ARGS[i + 1]
end

# Sample continuous random block volume fractions above a minimum threshold.
function get_random_f(rng::AbstractRNG, num_segments::Int, total_f::Float64, f_min::Float64)
    if num_segments == 0
        return Float64[]
    end
    if num_segments == 1
        return [total_f]
    end
    if f_min * num_segments >= total_f
        return fill(total_f / num_segments, num_segments)
    end
    remaining = total_f - (num_segments * f_min)
    temp_pts = sort(rand(rng, num_segments - 1))
    gaps = [temp_pts[1]; diff(temp_pts); 1.0 - temp_pts[end]]
    return gaps .* remaining .+ f_min
end

# Assign sequential 1..Nv node indices by sampling a legal connected tree-growth trajectory.
function sample_sequential_tree_growth(rng::AbstractRNG, base_edges::Vector{Tuple{Int, Int}})
    nv_total = maximum(max(u, v) for (u, v) in base_edges)
    adj = Dict{Int, Vector{Int}}(i => Int[] for i in 1:nv_total)
    for (u, v) in base_edges
        push!(adj[u], v)
        push!(adj[v], u)
    end

    start_node = rand(rng, 1:nv_total)
    old_to_new = Dict{Int, Int}(start_node => 1)
    grown_edges = Tuple{Int, Int}[]
    degrees = Dict{Int, Int}(1 => 0)

    for next_id in 2:nv_total
        frontier = Tuple{Int, Int}[]
        for visited_old in keys(old_to_new)
            for nbr_old in adj[visited_old]
                if !haskey(old_to_new, nbr_old)
                    push!(frontier, (visited_old, nbr_old))
                end
            end
        end
        parent_old, child_old = rand(rng, frontier)
        parent_new = old_to_new[parent_old]
        old_to_new[child_old] = next_id
        push!(grown_edges, (parent_new, next_id))
        degrees[parent_new] += 1
        degrees[next_id] = 1
    end

    return grown_edges, degrees
end

# Build an isomorphism-invariant deduplication signature at 1e-4 block-fraction precision.
function get_canonical_signature(chain::BlockCopolymer, group_key::String)
    blocks = chain.blocks
    endpoint_deg = Dict{String, Int}()
    for b in blocks
        e1 = string(b.E1.label)
        e2 = string(b.E2.label)
        endpoint_deg[e1] = get(endpoint_deg, e1, 0) + 1
        endpoint_deg[e2] = get(endpoint_deg, e2, 0) + 1
    end

    edge_tokens = String[]
    for b in blocks
        sp = occursin("A", string(b.segment.label)) ? "A" : "B"
        fv = round(b.f, digits=4)
        d1 = endpoint_deg[string(b.E1.label)]
        d2 = endpoint_deg[string(b.E2.label)]
        d_low, d_high = minmax(d1, d2)
        push!(edge_tokens, "$(sp):$(fv):$(d_low)-$(d_high)")
    end
    sort!(edge_tokens)
    return "$(group_key)|$(join(edge_tokens, ";"))"
end

# Generate one random copolymer instance for a specified higher-functionality tree template.
function generate_template_architecture(
    rng::AbstractRNG,
    base_edges::Vector{Tuple{Int, Int}},
    topo_label::String;
    minimum_f::Float64 = 0.03,
)
    total_blocks = length(base_edges)
    fA = rand(rng) * 0.90 + 0.05
    edges, degrees = sample_sequential_tree_growth(rng, base_edges)

    # Identify block pairs meeting at degree-2 linear junctions to enforce A/B alternation.
    edge_adj = [Int[] for _ in 1:total_blocks]
    for i in 1:total_blocks
        for j in (i + 1):total_blocks
            u1, v1 = edges[i]
            u2, v2 = edges[j]
            shared = intersect([u1, v1], [u2, v2])
            if !isempty(shared) && degrees[shared[1]] == 2
                push!(edge_adj[i], j)
                push!(edge_adj[j], i)
            end
        end
    end

    # Sample species assignments until both A and B appear and all degree-2 junctions alternate.
    edge_colors = Vector{Symbol}(undef, total_blocks)
    while true
        valid = true
        fill_tracker = falses(total_blocks)
        for i in 1:total_blocks
            forbidden = [edge_colors[j] for j in edge_adj[i] if fill_tracker[j]]
            choices = setdiff([:A, :B], forbidden)
            if isempty(choices)
                valid = false
                break
            end
            edge_colors[i] = rand(rng, choices)
            fill_tracker[i] = true
        end
        if valid && (:A in edge_colors) && (:B in edge_colors)
            break
        end
    end

    num_A = count(==(:A), edge_colors)
    num_B = total_blocks - num_A
    f_A_list = get_random_f(rng, num_A, fA, minimum_f)
    f_B_list = get_random_f(rng, num_B, 1.0 - fA, minimum_f)

    idx_A, idx_B = 1, 1
    blocks = PolymerBlock[]
    for i in 1:total_blocks
        u, v = edges[i]
        node_u = degrees[u] > 1 ? BranchPoint(Symbol("N$u")) : FreeEnd(Symbol("N$u"))
        node_v = degrees[v] > 1 ? BranchPoint(Symbol("N$v")) : FreeEnd(Symbol("N$v"))

        color = edge_colors[i]
        if color == :A
            f_val = f_A_list[idx_A]
            idx_A += 1
        else
            f_val = f_B_list[idx_B]
            idx_B += 1
        end
        push!(blocks, PolymerBlock(Symbol("b$i"), KuhnSegment(color), f_val, node_u, node_v))
    end

    chain = BlockCopolymer(Symbol("AB"), blocks; check=false)
    return chain, topo_label
end

# Convert a BlockCopolymer instance into zero-padded node and directed-edge graph arrays.
function polymer_to_gnn(chain::BlockCopolymer; N_max::Int = 32, D_feat::Int = 3)
    graph = BlockCopolymerGraph(chain)
    Nv = Graphs.nv(graph)
    if Nv > N_max
        return nothing
    end

    degs = Graphs.degree(graph)
    F_pad = zeros(Float32, N_max, D_feat)
    for i in 1:Nv
        F_pad[i, 1] = Float32(degs[i])
        neighbor_nodes = Graphs.neighbors(graph, i)
        if !isempty(neighbor_nodes)
            F_pad[i, 2] = Float32(sum(degs[n] for n in neighbor_nodes) / length(neighbor_nodes))
        end
    end

    edges_obj = collect(Graphs.edges(graph))
    num_edges = length(edges_obj)
    edge_index = zeros(Int64, 2, num_edges * 2)
    edge_attr = zeros(Float32, num_edges * 2, 2)

    for (idx, e) in enumerate(edges_obj)
        u, v = Graphs.src(e), Graphs.dst(e)
        edge_key = u < v ? (u, v) : (v, u)

        if haskey(graph.edge2block, edge_key)
            block = graph.edge2block[edge_key]
            f_val = Float32(block.f)
            label_str = string(block.segment.label)
            type_val = occursin("A", label_str) ? 1.0f0 : 0.0f0
        else
            @warn "Block attributes not found for edge ($u, $v); using fallback defaults"
            f_val, type_val = 0.0f0, 0.5f0
        end

        edge_index[1, 2 * idx - 1], edge_index[2, 2 * idx - 1] = u, v
        edge_attr[2 * idx - 1, 1], edge_attr[2 * idx - 1, 2] = f_val, type_val

        edge_index[1, 2 * idx], edge_index[2, 2 * idx] = v, u
        edge_attr[2 * idx, 1], edge_attr[2 * idx, 2] = f_val, type_val
    end

    return F_pad, edge_index, edge_attr
end

# Write one accepted architecture to paired MAT v5 and YAML files.
function save_sample(output_dir::String, group_key::String, sample_idx::Int, payload)
    F_pad, edge_index, edge_attr, chiN_star, k_star, topo_type, chain = payload
    sample_name = "$(group_key)_sample_$(lpad(sample_idx, 5, "0"))"
    base_path = joinpath(output_dir, sample_name)

    matopen("$(base_path).mat", "w") do file
        write(file, "F_pad", F_pad)
        write(file, "edge_index", edge_index)
        write(file, "edge_attr", edge_attr)
    end

    blocks_info = []
    for block in chain.blocks
        push!(blocks_info, Dict(
            "label" => string(block.label),
            "segment" => string(block.segment.label),
            "length" => block.f,
            "ends" => [string(block.E1.label), string(block.E2.label)],
        ))
    end

    config_dict = Dict(
        "system" => Dict(
            "χN_star" => chiN_star,
            "k_star" => k_star,
            "topology" => topo_type,
            "components" => [
                Dict(
                    "type" => "OTD",
                    "blocks" => blocks_info,
                ),
            ],
        ),
    )
    YAML.write_file("$(base_path).yml", config_dict)
end

# Generate the complete higher-functionality benchmark set and summary manifest.
function run_high_branching_generation(;
    count_per_group::Int = 500,
    output_dir::String,
    seed::Int = 20261204,
    minimum_f::Float64 = 0.03,
    chiN_min::Float64 = 0.1,
    chiN_max::Float64 = 1000.0,
)
    ispath(output_dir) && error("Output directory already exists: $output_dir")
    mkpath(output_dir)

    total_target = count_per_group * length(TOPOLOGY_SPECS)
    per_group_summary = Dict{String, Any}()
    start_time = time()

    println("Generating controlled higher-functionality benchmark | target = $total_target samples")
    for (g_idx, spec) in enumerate(TOPOLOGY_SPECS)
        rng = MersenneTwister(seed + 1009 * g_idx)
        seen = Set{String}()
        accepted = 0
        attempted = 0
        skipped_duplicate = 0
        skipped_range = 0
        skipped_error = 0

        while accepted < count_per_group
            attempted += 1
            chain, topo_type = generate_template_architecture(
                rng,
                spec.base_edges,
                spec.topo_label;
                minimum_f = minimum_f,
            )
            sig = get_canonical_signature(chain, spec.group_key)
            if sig in seen
                skipped_duplicate += 1
                continue
            end
            push!(seen, sig)

            try
                res = RPA.compute_stability_limit(chain; χN0 = 15.0, k2_max = 100.0)
                chiN_star = Float32(res[1])
                k_star = Float32(res[2])
                if !(chiN_min < chiN_star < chiN_max)
                    skipped_range += 1
                    continue
                end
                gnn_out = polymer_to_gnn(chain; N_max = 32, D_feat = 3)
                if isnothing(gnn_out)
                    skipped_error += 1
                    continue
                end
                accepted += 1
                save_sample(
                    output_dir,
                    spec.group_key,
                    accepted,
                    (gnn_out..., chiN_star, k_star, topo_type, chain),
                )
                if accepted % 100 == 0 || accepted == count_per_group
                    elapsed = round(time() - start_time, digits = 1)
                    println(
                        "  [$(spec.group_key)] accepted $accepted/$count_per_group | " *
                        "attempted=$attempted | dup=$skipped_duplicate | range_skip=$skipped_range | elapsed=$(elapsed)s",
                    )
                    flush(stdout)
                end
            catch
                skipped_error += 1
                continue
            end
        end

        per_group_summary[spec.group_key] = Dict(
            "topology_label" => spec.topo_label,
            "block_count" => spec.block_count,
            "max_degree" => spec.max_degree,
            "accepted" => accepted,
            "attempted" => attempted,
            "skipped_duplicate" => skipped_duplicate,
            "skipped_range" => skipped_range,
            "skipped_error" => skipped_error,
        )
    end

    summary_dict = Dict(
        "groups" => [spec.group_key for spec in TOPOLOGY_SPECS],
        "count_per_group" => count_per_group,
        "total_target" => total_target,
        "accepted_total" => sum(g["accepted"] for g in values(per_group_summary)),
        "seed" => seed,
        "minimum_f" => minimum_f,
        "chiN_min" => chiN_min,
        "chiN_max" => chiN_max,
        "per_group" => per_group_summary,
        "output_dir" => output_dir,
    )
    summary_path = joinpath(output_dir, "generation_summary.yml")
    YAML.write_file(summary_path, summary_dict)
    println("Generation complete! Summary saved to: $summary_path")
end

generation_seed = parse(Int, option("--seed", "20261204"))
count_per_group = parse(Int, option("--count-per-group", "500"))
count_per_group > 0 || error("Count per group must be positive")
default_out = joinpath(@__DIR__, "..", "datasets", "high_branching_$(count_per_group)_each")
output_dir = option("--output-dir", default_out)

run_high_branching_generation(
    count_per_group = count_per_group,
    output_dir = output_dir,
    seed = generation_seed,
)

