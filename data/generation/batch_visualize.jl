# Render per-sample polymer chain topology PNGs using PolymerArchitectureMakie and CairoMakie.
# Supports label-free or labeled batch visualization directly from sample YAML records.

using Pkg; Pkg.activate(@__DIR__)
using Random
using YAML
using Polymer
using PolymerArchitecture
using PolymerArchitectureMakie: visualize
using CairoMakie
using Graphs: nv, ne

# Parse optional command-line flag values with defaults.
function option(name::String, default::String)
    idx = findfirst(==(name), ARGS)
    isnothing(idx) && return default
    idx < length(ARGS) || error("Missing value for $name")
    return ARGS[idx + 1]
end

# Render a BlockCopolymerGraph without vertex or edge text labels.
function visualize_without_text(bcp::BlockCopolymer)
    bcg = BlockCopolymerGraph(bcp)
    return visualize(
        bcg;
        node_size=8.0,
        nlabels=fill("", nv(bcg)),
        elabels=fill("", ne(bcg)),
    )
end

# Reconstruct a BlockCopolymer instance from a sample YAML specification.
function load_bcp_from_yml(filepath::String)
    data = YAML.load_file(filepath)
    blocks_data = data["system"]["components"][1]["blocks"]
    topo_str = get(data["system"], "topology", "Random")
    topo_type = Symbol(topo_str)

    node_degrees = Dict{String, Int}()
    for b in blocks_data
        for node_name in b["ends"]
            node_degrees[node_name] = get(node_degrees, node_name, 0) + 1
        end
    end

    node_objs = Dict{String, Any}()
    for (name, deg) in node_degrees
        sym_name = Symbol(name)
        node_objs[name] = deg > 1 ? BranchPoint(sym_name) : FreeEnd(sym_name)
    end

    blocks = PolymerBlock[]
    for b in blocks_data
        label = Symbol(b["segment"])
        seg = KuhnSegment(Symbol(b["segment"]))
        f = Float64(b["length"])
        n1 = node_objs[b["ends"][1]]
        n2 = node_objs[b["ends"][2]]
        push!(blocks, PolymerBlock(label, seg, f, n1, n2))
    end

    return BlockCopolymer(topo_type, blocks; check=false)
end

# Export PNG visualizations for all or a random subset of YAML records in data_dir.
function process_dataset(data_dir::String, vis_dir::String; sample_size::Int=-1, show_labels::Bool=false)
    mkpath(vis_dir)
    sample_size == 0 && return

    yml_files = sort(filter(f -> endswith(f, ".yml") && f != "generation_summary.yml", readdir(data_dir)))
    if isempty(yml_files)
        println("No sample .yml files found in $data_dir")
        return
    end

    selected_files = sample_size > 0 ? shuffle(yml_files)[1:min(sample_size, length(yml_files))] : yml_files
    total = length(selected_files)
    println("Rendering $total topology PNGs from $data_dir -> $vis_dir")

    for (i, file) in enumerate(selected_files)
        filepath = joinpath(data_dir, file)
        base_name = splitext(file)[1]
        bcp = load_bcp_from_yml(filepath)
        topo_name = string(bcp.label)
        save_path = joinpath(vis_dir, "$(base_name)_$(topo_name).png")
        isfile(save_path) && continue

        fig = show_labels ? visualize(bcp; node_size=8.0) : visualize_without_text(bcp)
        save(save_path, fig)
        if mod(i, 100) == 0 || i == total
            println("  [$i/$total] Saved $(basename(save_path))")
        end
    end
end

function main()
    default_in = joinpath(@__DIR__, "..", "architecture_distributions", "architecture", "ood")
    default_out = joinpath(@__DIR__, "..", "..", "results", "figures", "architecture_distributions", "individual_topologies", "makie")
    data_dir = option("--input-dir", default_in)
    vis_dir = option("--output-dir", default_out)
    sample_size = parse(Int, option("--sample-size", "-1"))
    show_labels = lowercase(option("--show-labels", "false")) == "true"
    process_dataset(data_dir, vis_dir; sample_size=sample_size, show_labels=show_labels)
end

main()
