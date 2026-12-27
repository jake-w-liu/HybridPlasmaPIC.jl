# Run with Julia 1.13.5 and one thread from each of the two checkout projects.
using HybridPlasmaPIC
using LinearAlgebra
BLAS.set_num_threads(1)

const cells, per_node, dx = 256, 16, 0.25
const h, η = 1 / 64, 1 / 32

function build()
    grid = FourierGrid((cells,), (cells * dx,))
    model = HybridModel(TransportElectrons(2.0); η)
    st = HybridStepper(grid, model, CIC(), 0)
    fill!(st.fields.pe, 2)
    ions = map(1:2) do q
        ps = ParticleSet{1,Float64}(cells * per_node; q, m = q^2)
        ps.x[1] .= dx .* repeat(0:(cells-1), inner = per_node)
        fill!(ps.weight, dx / (q * per_node))
        fill!(ps.v[2], q == 1 ? 1 / 4 : -1 / 4)
        assign_global_particle_ids!(ps; species = q - 1)
    end
    init!(st, ions)
    return st, ions
end

function budget(st, ions)
    return energy_budget(ions, st.fields.B, st.fields.n, st.model.closure, st.g; pe = st.fields.pe)
end

function sample(dir, i)
    raw, archive = joinpath(dir, "raw"), joinpath(dir, "archive")
    setup = @timed build()
    st, ions = setup.value
    advance = @timed step!(st, ions, h)
    # Each species carries unit charge density. The two accelerations are
    # -η/2 and η/4. The first kick lasts h/2 and the heating uses that slip.
    u, v = 1 / 4 - η * h / 4, -1 / 4 + η * h / 8
    p = 2 + η * h * (u - v)^2
    @assert all(==(u), ions[1].v[2]) && all(==(v), ions[2].v[2])
    @assert all(==(p), st.fields.pe)
    diagnostics = @timed budget(st, ions)
    write_raw = @timed save_checkpoint(raw, st, ions)
    write_archive = @timed archive_run(archive, st, ions; rng_seed = 0)
    a, first = build()
    b, second = build()
    read_raw = @timed load_checkpoint!(a, first, raw)
    read_archive = @timed load_archive!(b, second, archive)
    @assert budget(a, first) == diagnostics.value == budget(b, second)
    for (model, rows) in ((st, ions), (a, first), (b, second))
        step!(model, rows, h)
    end
    for (model, rows) in ((a, first), (b, second))
        @assert budget(model, rows) == budget(st, ions)
        @assert model.fields.E == st.fields.E && model.fields.B == st.fields.B
        @assert model.fields.pe == st.fields.pe && model.step[] == st.step[]
        @assert model.time[] == st.time[] && model.friction.recoil == st.friction.recoil
        @assert all(s -> rows[s].v == ions[s].v && rows[s].x == ions[s].x, 1:2)
    end
    samples = (; setup, advance, diagnostics, write_raw, read_raw, write_archive, read_archive)
    for (label, x) in pairs(samples)
        println(i, '\t', label, '\t', 1000x.time, '\t', x.bytes)
    end
    flush(stdout)
end

function reduction(T, n, b)
    width = T(2)^(b ÷ 2 + 4)
    grid = FourierGrid((4,), (4width,))
    model = CoulombHybridModel(TransportElectrons(T(2)); resistivity = T(2)^b)
    st = HybridStepper(grid, model, CIC(), 0)
    fill!(st.fields.pe, n)
    ps = ParticleSet{1,T}(8)
    ps.x[1] .= repeat(width .* (0:3), 2)
    ps.weight .= width .* repeat([7, n - 7], inner = 4)
    ps.v[2] .= repeat(T[1, 0], inner = 4)
    opening = copy(ps.v[2])
    init!(st, [ps])
    recoil, heat = st.friction.recoil[1][2][1], st.friction.heat[1]
    dt = T(1 / 8)
    limit = recommended_dt(st)
    @assert dt <= limit
    step!(st, [ps], dt)
    error = maximum(abs, ps.v[2] - opening)
    println((; T, n, b, dt, limit, recoil, heat, error))
    return iszero(error) && iszero(heat) && iszero(recoil)
end

println((; VERSION, Sys.CPU_NAME, threads = Threads.nthreads(), cells, per_node, dx, h, η))
println("sample\toperation\tms\tallocated_bytes")
mktempdir() do dir
    for i = 0:7
        sample(dir, i)
    end
end
ok = reduction(Float64, 25, 50) & reduction(Float32, 13, 21)
println((peak_bytes = Sys.maxrss(),))
@assert ok
