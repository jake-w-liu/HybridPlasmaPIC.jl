# Matched cost and continuation of a nonuniform charged population between two plates.
using HybridPlasmaPIC, SHA

function cavity()
    grid = YeeGrid((8,), (4.0,); boundaries = (:pec,))
    species = [ParticleSet{1,Float64}(8; q, m) for (q, m) in ((-1, 1), (1, 2))]
    for (s, p) in enumerate(species)
        p.x[1] .= (0:7) ./ 2 .+ s / 8
        p.v[1] .= ifelse.(p.x[1] .< 2, -2.5, 2.5)
        p.v[2] .= p.x[1] ./ 8
        p.weight .= 1 / 8
        p.id .= 10s .+ (1:8)
    end
    st = ImplicitYeeEMPICStepper(
        grid,
        species;
        shape = YeeTriangularCloud(0.5),
        particle_boundary = :specular,
        subcycles = (2, 4),
        nonlinear_atol = 1e-10,
        nonlinear_rtol = 0,
    )
    st.fields.E[2] .= sinpi.((0:8) ./ 8) ./ 16
    return init!(st, species), species
end

function trial(directory, rep)
    raw, archive = joinpath(directory, "state"), joinpath(directory, "run")
    setup = @timed cavity()
    st, species = setup.value
    steps = @timed for h in (1 / 8, 3 / 32)
        step!(st, species, h)
    end
    diagnosis = @timed implicit_yee_em_diagnostics(st)
    d = diagnosis.value
    r = d.last_report
    gauss = diff(vec(Rational{BigInt}.(st.fields.E[1]))) - st.charge_np1[2:(end-1)]
    @assert d.conductor_charge_balance == -sum(gauss)
    @assert abs(d.conductor_charge_balance) <= 256eps(Float64)
    @assert d.specular_wall.counts == (0, 1) && all(iszero, d.specular_wall.wall_work)
    @assert max(r.gauss, r.continuity) <= 256eps(Float64)
    @assert maximum(r.exact_residuals) <= 1e-10
    @assert r.energy_change == sum(r.defects)
    save = @timed save_checkpoint(raw, st, species)
    pack = @timed archive_run(archive, st, species; rng_seed = 34)
    a, b = cavity(), cavity()
    restore = @timed load_checkpoint!(a..., raw)
    unpack = @timed load_archive!(b..., archive)
    function continuation(s, p)
        step!(s, p, 1 / 16)
        save_checkpoint(raw, s, p)
        return bytes2hex(sha256(read(raw)))
    end
    digest = continuation(st, species)
    @assert digest == continuation(a...) == continuation(b...)
    samples = (setup, steps, diagnosis, save, pack, restore, unpack)
    println("trial=$rep seconds=", map(m -> m.time, samples))
    println("bytes=", map(m -> m.bytes, samples), " peak=", Sys.maxrss())
    println("contacts=", d.specular_wall.counts, " digest=", digest)
    println("charge sum=", Float64(d.conductor_charge_balance), " residuals=", r.residuals)
end

println("Julia ", VERSION, ", threads ", Threads.nthreads())
println("setup, two steps, diagnostics, save, archive, load raw, load archive")
mktempdir() do directory
    for rep = 0:5
        trial(directory, rep)
    end
end
