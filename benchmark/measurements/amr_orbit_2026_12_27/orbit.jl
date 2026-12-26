# Run "write DIR" and then "check DIR" in two fresh Julia processes.
module InterfaceOrbit
using HybridPlasmaPIC, LinearAlgebra, Serialization
include("../../source_restart.jl")

# Serialization rebuilds the hierarchy's integer maps with different hash
# table storage. Compare every key and stored index, including those of the
# detached "original" copy, independently of the backing allocation.
const IndexMap = Dict{Tuple{Int,Tuple{Int,Int}},Int}
same(a::IndexMap, b::IndexMap) = isequal(a, b)

const DURATION = 1 / 8
const MESHES = (:graded, :uniform)

function build(n, layout)
    mesh = if layout === :graded
        splits = [(0, (i, j)) for i = (n÷2+1):n for j = 1:2]
        CartesianAMRHierarchy((n, 2), (1.0, 1.0), splits; periodic = (false, true))
    else
        CartesianAMRHierarchy((2n, 4), (1.0, 1.0); periodic = (false, true))
    end
    species = map((1.0, -1.0), (1.0, 2.0), (3 / 4, 1 / 2)) do q, m, weight
        p = ParticleSet{2,Float64}(1; q, m)
        p.x[1][1], p.x[2][1] = 0.5 - q / 16, 0.5 - q / 8
        p.v[1][1], p.weight[1] = q, weight
        return p
    end
    particles = collect(species)
    st = AdaptiveCompositeElectrostaticPIC(
        mesh,
        particles;
        clouds = (YeeTriangularCloud(0.25), YeeTriangularCloud(1.0)),
        electrode_gradient = (0.25, 0.0),
        permittivity = [lo[1] < 1 // 2 ? 1.0 : 4.0 for lo in mesh.lower],
        rtol = 1e-12,
    )
    return init!(st, particles), particles
end

function measure(f, tag, operation)
    sample = @timed f()
    println(
        join(
            (tag..., operation, sample.time, sample.compile_time, sample.bytes, Sys.maxrss()),
            '\t',
        ),
    )
    flush(stdout)
    return sample.value
end

function observe(st, species)
    b = composite_electrostatic_diagnostics(st, species)
    @assert b.inventory.particle == 1 // 4 && iszero(b.accounting_defect)
    @assert maximum(abs, b.weak_gauss_residual) <= b.solve_report.tolerance
    for (p, y) in zip(species, (3 / 8, 5 / 8))
        @assert max(abs(p.x[2][1] - y), abs(p.v[2][1]), abs(p.v[3][1])) < 1e-10
    end
    return b
end

function write_run(dir, trajectory, fields, n, layout, steps)
    label = (layout, n, steps)
    st, species = measure((label..., 0), :init) do
        build(n, layout)
    end
    mesh = st.mesh
    @assert length(mesh.addresses) == (layout === :graded ? 5n : 8n)
    for i = 0:steps
        tag = (label..., i)
        if i > 0
            measure(tag, :step) do
                step!(st, species, DURATION / steps)
            end
        end
        b = measure(tag, :diagnostics) do
            observe(st, species)
        end
        @assert st.time == i * DURATION / steps
        x, v = map(p -> p.x[1][1], species), map(p -> p.v[1][1], species)
        energy, work = Float64(b.field_energy), Float64(b.electrode.cumulative_work)
        println(trajectory, join((tag..., st.time, x..., v..., energy, work), '\t'))
        if i == steps
            @assert x[1] > 0.5 > x[2]
            for k in eachindex(mesh.addresses)
                bounds = (Float64.(mesh.lower[k])..., Float64.(mesh.upper[k])...)
                row = (label..., bounds..., b.E_mean[1][k], b.E_mean[2][k])
                println(fields, join(row, '\t'))
            end
        end
        if n == 8 && steps == 16 && i in (8, 16)
            path = joinpath(dir, string(layout, i))
            measure(tag, :save) do
                save_checkpoint(path, st, species)
            end
            if i == 8
                measure(tag, :archive) do
                    archive_run(path * ".archive", st, species; rng_seed = 0)
                end
            end
            serialize(path * ".diagnostics", b)
        end
    end
    flush(trajectory)
    flush(fields)
    return nothing
end

function check(dir, layout)
    label = (layout, 8, 16)
    path = joinpath(dir, string(layout))
    for (load!, suffix) in ((load_checkpoint!, ""), (load_archive!, ".archive"))
        st, species = build(8, layout)
        measure((label..., 8), nameof(load!)) do
            load!(st, species, path * "8" * suffix)
        end
        for i in (8, 16)
            expected = path * string(i)
            @assert same(deserialize(expected), HybridPlasmaPIC._checkpoint_state(st, species))
            saved = deserialize(expected * ".diagnostics")
            report = observe(st, species)
            @assert same(saved, report)
            lookup = saved.mesh.leaf_index
            lookup[first(keys(lookup))] += 1
            @assert !same(saved, report)
            if i == 8
                measure((label..., 16), :continue) do
                    for _ = 1:8
                        step!(st, species, DURATION / 16)
                    end
                end
            end
        end
    end
end

function main(mode, dir)
    @assert Threads.nthreads() == BLAS.get_num_threads() == 1
    println("mesh\tn\tsteps\ti\tphase\tseconds\tcompile_seconds\tbytes\tpeak_bytes")
    if mode == "write"
        mkdir(dir)
        open(joinpath(dir, "trajectory.tsv"), "w") do trajectory
            open(joinpath(dir, "fields.tsv"), "w") do fields
                println(trajectory, "mesh\tn\tsteps\ti\tt\tx1\tx2\tv1\tv2\tenergy\twork")
                println(fields, "mesh\tn\tsteps\txl\tyl\txr\tyr\tex\tey")
                for n in (4, 8, 16), steps in (4, 8, 16), layout in MESHES
                    write_run(dir, trajectory, fields, n, layout, steps)
                end
            end
        end
    elseif mode == "check"
        foreach(layout -> check(dir, layout), MESHES)
    else
        error("Expected write or check followed by a directory")
    end
    @assert Sys.maxrss() <= 4 * 2^30
end

main(ARGS...)
end
