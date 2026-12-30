# Julia 1.13+. Use three fresh processes for "write DIR", "check DIR" and "fine FINE".
module TransversePair
using HybridPlasmaPIC, LinearAlgebra, Serialization
include(joinpath(pkgdir(HybridPlasmaPIC), "benchmark", "source_restart.jl"))
const IndexMap = Dict{Tuple{Int,Tuple{Int,Int}},Int}
same(a::IndexMap, b::IndexMap) = isequal(a, b)

const DURATION = 1 / 4

function mesh(n, side)
    if side === :uniform
        return CartesianAMRHierarchy((2n, 2n), (1.0, 1.0); periodic = true)
    end
    @assert side in (:east, :south, :west)
    marked(i, j) = side === :east ? i > n ÷ 2 : side === :west ? i <= n ÷ 2 : j <= n ÷ 2
    splits = [(0, (i, j)) for i = 1:n for j = 1:n if marked(i, j)]
    return CartesianAMRHierarchy((n, n), (1.0, 1.0), splits; periodic = true)
end

function build(n, side)
    particles = [ParticleSet{2,Float64}(1; q = 1, m = 1), ParticleSet{2,Float64}(1; q = -1, m = 2)]
    for (p, x, y, vx, vy) in
        zip(particles, (15 / 16, 1 / 4), (5 / 16, 5 / 8), (3 / 4, -1 / 4), (1 / 2, -1 / 8))
        p.x[1][1], p.x[2][1], p.v[1][1], p.v[2][1], p.weight[1] = x, y, vx, vy, 1.0
    end
    st = AdaptiveCompositeElectrostaticPIC(
        mesh(n, side),
        particles;
        clouds = (YeeTriangularCloud(3 / 8), YeeTriangularCloud(1 / 2)),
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

function observe(st, particles)
    b = composite_electrostatic_diagnostics(st, particles)
    @assert iszero(b.inventory.particle) && iszero(b.inventory.background)
    @assert iszero(b.inventory.neutralizing_charge) && iszero(b.inventory.source_total)
    @assert iszero(b.accounting_defect) && all(iszero, b.harmonic_mean_field)
    @assert maximum(abs, b.full_gauss_residual) <= b.solve_report.tolerance
    @assert all(p -> iszero(p.v[3][1]), particles)
    return b
end

function record(io, tag, side, b, species, lifts)
    @assert b.time == tag[4] * DURATION / tag[3] && b.step == tag[4]
    pos = [species[s].x[d][1] + lifts[d, s] for s = 1:2 for d = 1:2]
    vel = [p.v[d][1] for p in species for d = 1:2]
    budget = Float64.((b.field_energy, b.mesh_work, b.physical_defect))
    println(io, join((tag..., side, b.time, pos..., vel..., budget...), '\t'))
end

function write_run(dir, trajectory, fields, mode, n, steps)
    label = (mode, n, steps)
    side = mode === :moving ? :east : :uniform
    st, species = measure((label..., 0), :init) do
        build(n, side)
    end
    lifts = zeros(Int, 2, 2)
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
        if i > 0
            for s = 1:2, d = 1:2
                lifts[d, s] += Int(b.transport.winding[s][d][1])
            end
        end
        record(trajectory, tag, side, b, species, lifts)
        if mode === :moving && i in (steps ÷ 4, 3steps ÷ 4)
            side = i == steps ÷ 4 ? :south : :west
            before = b
            measure(tag, :regrid) do
                regrid!(st, species, mesh(n, side))
            end
            b = measure(tag, :remeshed) do
                observe(st, species)
            end
            @assert b.kinetic_energy == before.kinetic_energy
            @assert b.mesh_work - before.mesh_work == b.field_energy - before.field_energy
            @assert b.physical_defect == before.physical_defect &&
                    b.regrid_count == before.regrid_count + 1
            record(trajectory, tag, side, b, species, lifts)
        end
        if i == steps
            @assert lifts == [1 0; 0 0]
            @assert st.regrid_count == (mode === :moving ? 2 : 0)
            for k in eachindex(st.mesh.addresses)
                lo = Int.(2n .* st.mesh.lower[k])
                span = Int(2n * (st.mesh.upper[k][1] - st.mesh.lower[k][1]))
                @assert span == 2n * (st.mesh.upper[k][2] - st.mesh.lower[k][2])
                println(fields, join((label..., lo..., span, b.E_mean[1][k], b.E_mean[2][k]), '\t'))
            end
        end
        if n == 8 && steps == 16 && i in (8, 16)
            path = joinpath(dir, string(mode, i))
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
end

function check(dir, mode)
    label = (mode, 8, 16)
    path = joinpath(dir, string(mode))
    for (load!, suffix) in ((load_checkpoint!, ""), (load_archive!, ".archive"))
        st, species = build(8, mode === :moving ? :east : :uniform)
        measure((label..., 8), nameof(load!)) do
            load!(st, species, path * "8" * suffix)
        end
        for i in (8, 16)
            expected = path * string(i)
            state = deserialize(expected)
            @assert same(state, HybridPlasmaPIC._checkpoint_state(st, species))
            saved = deserialize(expected * ".diagnostics")
            @assert same(saved, observe(st, species))
            if i == 8
                try
                    step!(st, species, DURATION / 8)
                    error("Accepted a change to the fixed interval")
                catch err
                    @assert err isa ArgumentError && occursin("duration is fixed", err.msg)
                end
                @assert same(state, HybridPlasmaPIC._checkpoint_state(st, species))
                @assert same(saved, observe(st, species))
                measure((label..., 16), :continue) do
                    for step = 9:16
                        step!(st, species, DURATION / 16)
                        if mode === :moving && step == 12
                            regrid!(st, species, mesh(8, :west))
                        end
                    end
                end
            end
        end
    end
end

function main(operation, dir)
    @assert Threads.nthreads() == BLAS.get_num_threads() == 1
    println("mesh\tn\tsteps\ti\tphase\tseconds\tcompile_seconds\tbytes\tpeak_bytes")
    if operation == "check"
        foreach(mode -> check(dir, mode), (:moving, :uniform))
    elseif operation in ("write", "fine")
        sizes = operation == "fine" ? (32,) : (4, 8, 16)
        counts = operation == "fine" ? (16,) : (4, 8, 16)
        mkdir(dir)
        open(joinpath(dir, "trajectory.tsv"), "w") do trajectory
            open(joinpath(dir, "fields.tsv"), "w") do fields
                println(
                    trajectory,
                    "mesh\tn\tsteps\ti\tside\tt\tx1\ty1\tx2\ty2\tvx1\tvy1\tvx2\tvy2\tenergy\twork\tdefect",
                )
                println(fields, "mesh\tn\tsteps\tix\tiy\tspan\tex\tey")
                for n in sizes, steps in counts, mode in (:moving, :uniform)
                    write_run(dir, trajectory, fields, mode, n, steps)
                end
            end
        end
    else
        error("Expected write, check or fine followed by a directory")
    end
    @assert Sys.maxrss() <= 4 * 2^30
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS...)
end
end
