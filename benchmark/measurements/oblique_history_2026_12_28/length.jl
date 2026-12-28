# Additional longitudinal-size check for Case 42. Preserve the original
# marker order in the overlap. Draw only the appended plasma independently.
using HybridPlasmaPIC, Random, LinearAlgebra, FFTW
include(
    joinpath(pkgdir(HybridPlasmaPIC), "validation", "42_preisser2020_oblique_shock", "shock.jl"),
)
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
function box(L, seed)
    cfg = _OBLIQUE_BASE
    proto, rows = _oblique_shock_model(cfg, seed)
    L == 80 && return proto, rows
    @assert L == 160
    rng = Xoshiro(seed + 9000)
    (; width, cell) = cfg
    shock = _OBLIQUE_SHOCK
    ext = map(enumerate(rows)) do (s, ps)
        n = length(ps.weight)
        count = 2n
        out = ParticleSet{2,Float64}(count; q = ps.q, m = ps.m)
        leaves(p) = (p.x..., p.v..., p.weight, p.id, p.tag)
        for (a, b) in zip(leaves(out), leaves(ps))
            copyto!(a, 1, b, 1, n)
        end
        spread = s == 1 ? shock.proton_spread : shock.helium_spread
        for i = (n+1):count
            out.x[1][i] = 80.0 + 80.0 * rand(rng)
            out.x[2][i] = width * rand(rng)
            out.v[1][i] = -shock.drift + spread * randn(rng)
            out.v[2][i] = spread * randn(rng)
            out.v[3][i] = spread * randn(rng)
            out.weight[i] = ps.weight[1]
            out.id[i] = global_particle_id(i; species = s - 1)
        end
        for (a, b) in zip(leaves(out), leaves(ps))
            @assert isequal(view(a, 1:n), b)
        end
        out
    end
    op = MixedShockOperators((Int(L / cell) + 1, Int(width / cell)), (Float64(L), width))
    field = (cosd(shock.angle), sind(shock.angle), 0.0)
    controls = proto.controls
    st = OpenHallHybrid(
        op,
        proto.model,
        ext,
        proto.sources;
        rng = Xoshiro(seed + 1000),
        ion_boundary = (:specular, :absorbing),
        targets = proto.targets,
        normal_field = field[1],
        B = map(b -> fill(b, op.n), field),
        field_rtol = 1e-6,
        max_levels = 12,
        max_births = controls.max_births,
        max_particles = sum(p -> length(p.id), ext) + controls.max_births,
        max_draws = controls.max_draws,
    )
    init!(st, ext)
    @assert st.sat_speeds == proto.sat_speeds && st.fluxes == proto.fluxes
    @assert all(c -> isequal(st.fields.B[c][1:161, :], proto.fields.B[c]), 1:3)
    @assert isequal(st.fields.n[1:160, :], proto.fields.n[1:160, :])
    @assert all(c -> isequal(st.fields.ui[c][1:160, :], proto.fields.ui[c][1:160, :]), 1:3)
    return st, ext
end

function record(io, inject, st, ps, i)
    time = i / _OBLIQUE_BASE.steps
    p = _oblique_shock_profile(time, st, ps)
    n = st.op.n[2]
    for j in eachindex(p.x)
        # A complex amplitude for every component at ky = pi and pi/2.
        modes = ntuple(6) do a
            v = st.fields.B[mod1(a, 3)]
            k = a <= 3 ? 8 : 4
            sum(v[j, l] * cispi(-2k * (l - 1) / n) for l = 1:n) / n
        end
        row = (i, time, p.x[j], p.B[j], p.protons[j], p.helium[j], real.(modes)..., imag.(modes)...)
        println(io, join(row, '\t'))
    end
    for (ix, b) in enumerate(st.births)
        println(inject, join((i, ix, b.count, b.mass, b.charge, b.momentum..., b.kinetic), '\t'))
    end
    flush(inject)
    flush(io)
    return p
end
function simulate(L, seed, steps, root)
    @assert 1 <= steps <= 4000 && iszero(steps % 25)
    mkpath(root)
    file = joinpath(root, "run-$(L)-$(seed)")
    @assert !isfile(file * ".tsv")
    println((; VERSION, L, seed, steps, threads = Threads.nthreads()))
    init = @timed box(L, seed)
    st, ps = init.value
    println((; setup = init.time, init.bytes, peak = Sys.maxrss()))
    GC.gc(true)
    start = time_ns()
    history = Any[]
    open(file * ".tsv", "w") do io
        open(file * ".inflow", "w") do inject
            record(io, inject, st, ps, 0)
            for i = 1:steps
                step!(st, ps, 1 / _OBLIQUE_BASE.steps)
                if i % 25 == 0
                    p = record(io, inject, st, ps, i)
                    if p.time in _OBLIQUE_TIMES
                        push!(history, p)
                    end
                    if i % 250 == 0 || i == 25 || i == steps
                        println((;
                            i,
                            p.time,
                            front = p.time >= 20 ? _oblique_front(p) : nothing,
                            seconds = (time_ns() - start) / 1e9,
                            ions = sum(s -> length(s.id), ps),
                            peak = Sys.maxrss(),
                            rhs = st.last_report.rhs_evaluations,
                        ))
                        flush(stdout)
                    end
                end
            end
        end
    end
    if steps == 4000
        @assert length(history) == 9
        println(_oblique_means(identity.(history)))
    end
end
simulate(parse(Int, ARGS[1]), parse(Int, ARGS[2]), parse(Int, ARGS[3]), ARGS[4])
