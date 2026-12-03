# Generate block-balanced 2- to 5-block copolymer architectures and RPA spinodal labels.
# Exports padded PyTorch Geometric graph matrices (.mat) and block metadata (.yml).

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

# Build a canonical string signature for composition and topology deduplication.
function get_chain_signature(chain::BlockCopolymer, topo_type::String)
    blocks = chain.blocks
    n = length(blocks)
    
    # Encode monomer species sequence as binary indicators (A = 1, B = 0).
    seg_types = Int[]
    for b in blocks
        label = string(b.segment.label)
        push!(seg_types, occursin("A", label) ? 1 : 0)
    end
    
    # Round block volume fractions to six decimals for diblocks and four decimals for 3-5 blocks.
    if n == 2
        f_vals = round.([b.f for b in blocks], digits=6)
    else
        f_vals = round.([b.f for b in blocks], digits=4)
    end
    
    # Combine topology label, block count, species sequence, and rounded fractions.
    seg_str = join(seg_types, ",")
    f_str   = join(f_vals, ",")
    
    return "$(topo_type)_$(n)_$(seg_str)_$(f_str)"
end

# Partition a total volume fraction into bounded discrete increments.
function rand_positive_numbers(rng::AbstractRNG, n::Int, total::Float64, minimum::Float64)
    total_int = round(Int, 1000 * total)
    min_int = round(Int, 1000 * minimum)
    numbers = [0]
    for i in 1:n-1
        upper_bound = total_int - (n-i)*min_int - sum(numbers)
        if min_int <= upper_bound
            number = rand(rng, min_int:upper_bound)
        else
            number = min_int  # Clamp to minimum block fraction when upper bound is tight.
        end
        push!(numbers, number)
    end
    push!(numbers, total_int - sum(numbers))
    return numbers[2:end] ./ 1000.0
end

# Sample continuous random block volume fractions above a minimum threshold.
function get_random_f(rng::AbstractRNG, num_segments::Int, total_f::Float64, f_min::Float64)
    if num_segments == 0 return Float64[] end
    if num_segments == 1 return [total_f] end
    if f_min * num_segments >= total_f
        return fill(total_f / num_segments, num_segments)
    end
    remaining = total_f - (num_segments * f_min)
    temp_pts = sort(rand(rng, num_segments - 1))
    gaps = [temp_pts[1]; diff(temp_pts); 1.0 - temp_pts[end]]
    return gaps .* remaining .+ f_min
end

# Generate an acyclic copolymer tree with alternating species across linear junctions.
function generate_random_architecture(rng::AbstractRNG, total_blocks::Int; minimum_f=0.03)
    # Sample overall A-block volume fraction across [0.001, 0.999] for diblocks and [0.05, 0.95] otherwise.
    if total_blocks == 2
        fA = rand(rng) * 0.998 + 0.001
    else
        fA = rand(rng) * 0.90 + 0.05
    end
    
    # Grow a random acyclic tree with maximum junction functionality of four.
    edges = Tuple{Int, Int}[]
    degrees = Dict{Int, Int}(1 => 0)
    active_nodes = [1]
    
    for new_node in 2:(total_blocks + 1)
        # Cap junction functionality at degree four to maintain physically realistic branching.
        candidates = [n for n in active_nodes if degrees[n] < 4]
        if isempty(candidates)
            candidates = active_nodes
        end
        parent = rand(rng, candidates)
        push!(edges, (parent, new_node))
        
        degrees[parent] += 1
        degrees[new_node] = 1
        push!(active_nodes, new_node)
    end
    
    # Identify pairs of blocks meeting at degree-2 linear junctions.
    edge_colors = Vector{Symbol}(undef, total_blocks)
    edge_adj = [Int[] for _ in 1:total_blocks]
    for i in 1:total_blocks
        for j in i+1:total_blocks
            u1, v1 = edges[i]
            u2, v2 = edges[j]
            shared = intersect([u1, v1], [u2, v2])
            if !isempty(shared) && degrees[shared[1]] == 2
                push!(edge_adj[i], j)
                push!(edge_adj[j], i)
            end
        end
    end
    
    # Assign block species greedily so linearly adjacent blocks always alternate.
    for i in 1:total_blocks
        forbidden = [edge_colors[j] for j in edge_adj[i] if isassigned(edge_colors, j)]
        choices = setdiff([:A, :B], forbidden)
        # Fall back to random species selection only if both choices are constrained.
        edge_colors[i] = isempty(choices) ? rand(rng, [:A, :B]) : rand(rng, choices)
    end
    
    # Ensure both A and B monomer species appear at least once.
    if !(:A in edge_colors) edge_colors[rand(rng, 1:total_blocks)] = :A end
    if !(:B in edge_colors) edge_colors[rand(rng, 1:total_blocks)] = :B end
    
    # Partition A and B volume fractions across their respective blocks.
    num_A = count(==( :A ), edge_colors)
    num_B = total_blocks - num_A
    f_A_list = get_random_f(rng, num_A, fA, minimum_f)
    f_B_list = get_random_f(rng, num_B, 1.0 - fA, minimum_f)
    
    # Instantiate PolymerBlock objects with free-end and branch-point junctions.
    idx_A, idx_B = 1, 1
    blocks = PolymerBlock[]
    
    for i in 1:total_blocks
        u, v = edges[i]
        # Assign FreeEnd to degree-1 terminals and BranchPoint to internal junctions.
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
        
        b = PolymerBlock(Symbol("b$i"), KuhnSegment(color), f_val, node_u, node_v)
        push!(blocks, b)
    end
    
    chain = BlockCopolymer(Symbol("AB"), blocks; check=false)
    topo_type = "Random_$(total_blocks)blocks"
    
    return chain, topo_type, total_blocks
end

# Convert a BlockCopolymer instance into zero-padded node and edge graph arrays.
function polymer_to_gnn(chain; N_max::Int=20, D_feat::Int=2)
    blocks = chain.blocks
    N_blocks = length(blocks)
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
            avg_neighbor_deg = sum(degs[n] for n in neighbor_nodes) / length(neighbor_nodes)
            F_pad[i, 2] = Float32(avg_neighbor_deg)
        else
            F_pad[i, 2] = 0.0f0
        end
    end
    
    edges_obj = collect(Graphs.edges(graph))
    num_edges = length(edges_obj)
    
    edge_index = zeros(Int64, 2, num_edges * 2)
    edge_attr = zeros(Float32, num_edges * 2, 2)
    
    for (idx, e) in enumerate(edges_obj)
        u, v = Graphs.src(e), Graphs.dst(e)
        
        # Order endpoints canonically to match keys in graph.edge2block.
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
        
        edge_index[1, 2idx-1], edge_index[2, 2idx-1] = u, v
        edge_attr[2idx-1, 1], edge_attr[2idx-1, 2] = f_val, type_val
        
        edge_index[1, 2idx], edge_index[2, 2idx] = v, u
        edge_attr[2idx, 1], edge_attr[2idx, 2] = f_val, type_val
    end
    
    return F_pad, edge_index, edge_attr
end

# Run multi-threaded architecture sampling and RPA evaluation per block count.
function run_generation_by_blockcount(targets::Dict{Int, Int})
    datasets = Dict{Int, Any}()
    seen_signatures = Dict{Int, Set{String}}()
    data_locks = Dict{Int, ReentrantLock}()
    stats = Dict{Int, Dict{String, Int}}()
    
    for n in keys(targets)
        datasets[n] = []
        seen_signatures[n] = Set{String}()
        data_locks[n] = ReentrantLock()
        stats[n] = Dict{String, Int}()
    end
    
    seen_lock = ReentrantLock()
    
    num_threads = Threads.nthreads()
    total_target = sum(values(targets))
    target_keys = collect(keys(targets))
    println("Multi-threaded grouped generation | threads: $num_threads | total target: $total_target")
    for n in sort(target_keys)
        println("  - $n blocks: $(targets[n]) samples")
    end
    start_time = time()

    @sync for t in 1:num_threads
        Threads.@spawn begin
            local_rng = MersenneTwister(generation_seed + Threads.threadid())
            
            while true
                # Terminate worker loop once every block-count stratum reaches its target quota.
                all_done = true
                for n in sort(target_keys)
                    c = lock(data_locks[n]) do
                        length(datasets[n]) < targets[n]
                    end
                    if c
                        all_done = false
                        break
                    end
                end
                all_done && break
                
                # Select an unfinished block-count stratum at random.
                candidates = [n for n in target_keys if lock(data_locks[n]) do
                    length(datasets[n]) < targets[n]
                end]
                isempty(candidates) && break
                target_blocks = rand(local_rng, candidates)
                
                chain, topo_type, n_b = generate_random_architecture(local_rng, target_blocks; minimum_f=0.03)
                n_max_val = 32
                
                # Reject architectures whose rounded signature was already evaluated.
                sig = get_chain_signature(chain, topo_type)
                is_new = lock(seen_lock) do
                    if sig in seen_signatures[target_blocks]
                        false
                    else
                        push!(seen_signatures[target_blocks], sig)
                        true
                    end
                end
                is_new || continue
                
                try
                    res = RPA.compute_stability_limit(chain; χN0=15.0, k2_max=100.0)
                    χN_star = res[1]
                    k_star = res[2]
                    
                    if 0.1 < χN_star < 5000.0
                        gnn_out = polymer_to_gnn(chain; N_max=n_max_val, D_feat=3)
                        
                        if !isnothing(gnn_out)
                            lock(data_locks[target_blocks]) do
                                if length(datasets[target_blocks]) < targets[target_blocks]
                                    push!(datasets[target_blocks], (gnn_out..., Float32(χN_star), Float32(k_star), topo_type, chain))
                                    stats[target_blocks][topo_type] = get(stats[target_blocks], topo_type, 0) + 1
                                    
                                    # Periodically print throughput and deduplication statistics.
                                    current_counts = [length(datasets[n]) for n in sort(target_keys)]
                                    total_current = sum(current_counts)
                                    
                                    if total_current % 500 == 0
                                        elapsed = round(time() - start_time, digits=1)
                                        percent = round(total_current / total_target * 100, digits=2)
                                        sps = total_current / elapsed
                                        eta_h = floor(Int, (total_target - total_current) / sps / 3600)
                                        eta_m = floor(Int, ((total_target - total_current) / sps % 3600) / 60)
                                        
                                        count_str = join(["$n:$v" for (n,v) in zip(sort(target_keys), current_counts)], " ")
                                        dup_total = sum(length, values(seen_signatures))
                                        dup_pct = round(dup_total / (total_current + dup_total) * 100, digits=1)
                                        print("\r\x1b[K>> $percent% ($total_current/$total_target) | seen:$dup_pct% | ETA: $(eta_h)h$(eta_m)m | $count_str")
                                        flush(stdout)
                                    end
                                end
                            end
                        end
                    end
                catch
                    continue
                end
            end
        end
    end
    
    println("\n\nGeneration complete! Sample distribution by block count:")
    stat_keys = collect(keys(stats))
    for n in sort(stat_keys)
        println("  [$n blocks]")
        for (k, v) in stats[n]
            println("    - $k: $v samples")
        end
    end
    return datasets, stats
end

# Look up an optional CLI flag value or fall back to its default.
function option(name, default)
    i = findfirst(==(name), ARGS)
    isnothing(i) && return default
    i < length(ARGS) || error("Missing value for $name")
    return ARGS[i + 1]
end
generation_seed = parse(Int, option("--seed", "42"))
count_per_block = parse(Int, option("--count-per-block", "30000"))
count_per_block > 0 || error("Count must be positive")
output_base_dir = option("--output-dir", joinpath(@__DIR__, "..", "datasets", "raw_2to5"))
ispath(output_base_dir) && error("Output already exists: $output_base_dir")
mkpath(output_base_dir)

# Configure target sample counts for 2- to 5-block strata.
targets = Dict(n => count_per_block for n in 2:5)
datasets, final_stats = run_generation_by_blockcount(targets)

txt_path = joinpath(output_base_dir, "nnumber_summary.txt")
open(txt_path, "w") do file
    println(file, "Generation complete! Sample distribution by block count:")
    final_stat_keys = collect(keys(final_stats))
    for n in sort(final_stat_keys)
        println(file, "  [$n blocks]")
        for (k, v) in final_stats[n]
            println(file, "    - $k: $v samples")
        end
    end
end
println("\nSummary report saved to: $txt_path")

println("\nSaving samples to per-block-count subdirectories...")

# Write paired MAT graph arrays and YAML metadata into per-block subdirectories.
dataset_keys = collect(keys(datasets))
Threads.@threads for n in sort(dataset_keys)
    output_dir = joinpath(output_base_dir, "$(n)blocks")
    mkpath(output_dir)
    
    data_list = datasets[n]
    total_to_save = length(data_list)
    
    for (i, data) in enumerate(data_list)
        F_pad, edge_index, edge_attr, χN_star, k_star, topo_type, chain = data

        sample_name = "sample_$(lpad(i, 5, "0"))"
        base_path = joinpath(output_dir, sample_name)

        # Write padded node and edge tensors to MAT format.
        matopen("$(base_path).mat", "w") do file
            write(file, "F_pad", F_pad)
            write(file, "edge_index", edge_index)
            write(file, "edge_attr", edge_attr)
        end

        # Collect block labels, species, volume fractions, and endpoint identifiers.
        blocks_info = []
        for block in chain.blocks
            push!(blocks_info, Dict(
                "label" => string(block.label),
                "segment" => string(block.segment.label),
                "length" => block.f,
                "ends" => [string(block.E1.label), string(block.E2.label)]
            ))
        end

        # Assemble the system metadata dictionary.
        config_dict = Dict(
            "system" => Dict(
                "χN_star" => χN_star,
                "k_star" => k_star,
                "topology" => topo_type,  
                "components" => [
                    Dict(
                        "type" => "OTD",
                        "blocks" => blocks_info
                    )
                ]
            )
        )

        # Write system metadata to YAML.
        YAML.write_file("$(base_path).yml", config_dict)
    end
    
    println("  [OK] $n blocks: $total_to_save samples saved to $output_dir/")
end

println("\nAll samples saved by block count.")
println("Output directory structure:")
for n in sort(dataset_keys)
    println("  - $(n)blocks/ -> $(length(datasets[n])) samples")

end
