using Test, HybridPlasmaPIC, LinearAlgebra, Serialization
const H = HybridPlasmaPIC
const R = H.Raycon
const Q = Rational{BigInt}
include("reference.jl")
const A = IndependentRF
const HSTEP = 1 / 8192
const DURATIONS = (1, 1, 2, 1, 2)
const POLICY = ((Float64, true, :resolved), (Float32, false, :midpoint))
const OUT = ENV["RAYCON_STUDY"]
const LOGPOWER = -1.375
const EGAIN = 0.625
const IGAIN = 0.8125
const LAUNCH_E = 128
const LAUNCH_I = 64
function native(full, T)
    p = R.RayconProblem(;
        eq = R.SolovevEquilibrium(;
            b0 = A.B0,
            r0 = A.radius0,
            q0 = A.q0,
            iaspr = A.aspect,
            elong = A.kappa,
        ),
        amass = [4.0, 1 / 1836, 2.0],
        acharge = [2.0, -1.0, 1.0],
        n0 = collect(A.n0),
        na = fill(A.alpha, 3),
        nb = ones(3),
        t0 = collect(A.T0),
        ta = fill(A.alpha, 3),
        tb = [0.7, 0.6, 1.2],
        freq = A.freq,
        kphi = A.kphi,
        model = full ? :cld3x3 : :cld2x2,
    )
    u = PlasmaUnits(A.source_n[2], 1.0, 2A.mp, A.e, 4e-7 * pi, A.light)
    di = inertial_length(u)
    m = ToroidalAnnulusGrid(
        (3, 7, 3);
        T,
        R0 = A.radius0 / di,
        r_inner = 0.04 / di,
        r_outer = 0.14 / di,
        elongation = A.kappa,
    )
    shot = (
        s = A.launch_label,
        theta = A.theta,
        kr = -32.0di,
        kz = 0.0,
        m = A.mode,
        lnE20 = LOGPOWER,
        sigma_span = A.span,
        max_conversions = 0,
        rtol = 1e-9,
        atol = 1e-10,
    )
    return (; p, u, m, di, shot)
end
function ref(full, corr = A.neutral)
    a, b = map(n -> A.integrate(n, full, corr), (32768, 65536))
    for x in (a, b)
        @test abs(sum(x.fractions) + x.left - 1) < 2e-8
        @test abs(x.residual) < 1e-8
    end
    @test maximum(abs, a.fractions .- b.fractions) < 2e-8
    @test maximum(abs, a.mapped .- b.mapped) < 2e-8
    return b
end
function standalone(full, T)
    (; p, u, m, di, shot) = native(full, T)
    baseline = ref(full)
    scale = exp(-LOGPOWER)
    traced = R.trace_rays(u, p; shot..., amplitude = true)
    wave = only(traced.amplitude)
    @test wave.status === only(traced.rays).status === :end_of_span
    terminal = wave.y[:, end] .* [di, di, 1 / di, 1 / di]
    errors = wave.dep[:, end] .* scale .- collect(baseline.fractions)
    println((; mode = p.model, T, terminal = terminal, baseline, errors))
    @test norm(terminal - collect(baseline.terminal)) <= 1e-7 * norm(terminal)
    @test maximum(abs, errors) < 2e-7
    @test abs(sum(wave.dep[:, end]) * scale + exp(last(wave.lnP) - LOGPOWER) - 1) < 1e-12
    noheat = only(R.trace_rays(u, p; shot..., amplitude = true, damping = false).amplitude)
    @test all(iszero, noheat.dep) && all(==(LOGPOWER), noheat.lnP)
    radii = map(j -> A.radius((wave.y[1, j] * di, wave.y[2, j] * di)), axes(wave.y, 2))
    crossings = findall(i -> (radii[i] < 0.04) != (radii[i+1] < 0.04), 1:length(radii)-1)
    @test length(crossings) == baseline.crossings
    width = sum(i -> wave.dep[:, i+1] - wave.dep[:, i], crossings) .* scale
    for deposition in (:midpoint, :resolved)
        e = raycon_annulus_heating(
            m,
            p,
            traced;
            electron_species = 2,
            electron_power = 1,
            deposition,
        )
        i = map(((1, 2), (3, 1))) do (k, pop)
            rate = raycon_annulus_ion_heating(
                m,
                u,
                p,
                traced;
                ion_species = k,
                population = pop,
                ion_power = 1,
                deposition_scale = scale,
                deposition,
            )
            @test rate.annulus_power + rate.outside_power == Q(scale) * Q(wave.dep[k, end])
            @test all(>=(0), rate.node_power) && 3sum(rate.node_power) == rate.annulus_power
            rate
        end
        normalized = [
            Float64(i[1].annulus_power),
            Float64(e.annulus_power) * baseline.fractions[2],
            Float64(i[2].annulus_power),
        ]
        error = normalized .- collect(baseline.mapped)
        println((; deposition, mode = p.model, T, mapped = normalized, error, width))
        @test all(abs.(error) .<= (deposition === :resolved ? 7e-5 : width .+ 2e-7))
    end
    flush(stdout)
end

function simulation(
    T,
    full,
    deposition;
    electrons = true,
    ions = true,
    dry = false,
    bad = false,
    launch_e = LAUNCH_E,
    launch_i = LAUNCH_I,
)
    (; p, u, m, di, shot) = native(full, T)
    kev = u.B0^2 / (1e3u.mu0 * u.n0 * u.e)
    pe = T(A.source_T[2] / kev)
    particles = map((3, 1)) do key
        q = key == 3 ? 1 : 2
        pop = ParticleSet{3,T}(2 * 7 * 3 * 8; q, m = q)
        load_toroidal_annulus_cold!(
            pop,
            m;
            number_density = A.source_n[key] / u.n0,
            particles_per_cell = (2, 2, 2),
        )
        v = sqrt(A.source_T[key] / (kev * q))
        for c = 1:3
            for j in eachindex(pop.weight)
                phase = floor(Int, 2 * Float64(pop.x[3][j]) / m.dx[3])
                pop.v[c][j] = (isodd(phase) ? -v : v)
            end
        end
        pop
    end
    feedback = (flux_surfaces = (0.4,), blend_span = (0.1, 0.7), poloidal_samples = 64)
    pairs = (3 => 1, 1 => 2)
    e =
        electrons ?
        raycon_annulus_heating(
            m,
            u,
            p;
            electron_species = 2,
            electron_power = launch_e,
            launch_energy = dry ? 0.0 : 3launch_e * HSTEP,
            deposition,
            shot...,
            feedback = (; feedback..., deposition_scale = EGAIN * exp(-LOGPOWER)),
            power_envelope = (times = (0, HSTEP, 3HSTEP, 6HSTEP), gains = (0, 1, 1, 0)),
        ) : nothing
    i =
        ions ?
        raycon_annulus_ion_heating(
            m,
            u,
            p,
            pairs;
            ion_power = launch_i,
            launch_energy = dry ? 0.0 : 2.25launch_i * HSTEP,
            deposition,
            shot...,
            feedback = (; feedback..., ion_populations = pairs),
            deposition_scale = (bad ? 4 : IGAIN) * exp(-LOGPOWER),
            power_envelope = (times = (0, 2HSTEP, 5HSTEP), gains = (0.5, 1, 0)),
        ) : nothing
    species = collect(particles)
    st = ToroidalAnnulusHybridPIC(
        m,
        species;
        rf_heating = e,
        ion_rf_heating = i,
        pe0 = fill(pe, m.n),
        pressure_reservoir = (pe, pe),
        beta0 = toroidal_annulus_vacuum_flux(m; strength = 1.0),
    )
    init!(st, species)
    return st
end

function same(@nospecialize(a), @nospecialize(b))
    a === b && return true
    typeof(a) === typeof(b) || return false
    if a isa AbstractArray
        return axes(a) == axes(b) && all(i -> same(a[i], b[i]), eachindex(a, b))
    end
    if isbitstype(typeof(a)) || a isa Union{Number,Symbol,Type,AbstractString}
        return isequal(a, b)
    end
    return all(j -> same(getfield(a, j), getfield(b, j)), 1:nfields(a))
end

function material(p)
    m = Q(p.m) .* Q.(p.weight)
    v = map(a -> Q.(a), p.v)
    return (
        charge = Q(p.q) * sum(Q, p.weight),
        momentum = map(a -> sum(a .* m), v),
        kinetic = sum(a -> sum(a .^ 2 .* m) / 2, v),
    )
end

# Reconstruct CIC directly from the logical displacement to each node.
# For pressure remove the velocity mean separately for each species/site.
function physical(st)
    m = st.mesh
    nr, nt, nz = m.n
    v = zeros(Float64, m.n)
    number = zeros(Float64, m.n)
    Ji = zeros(Float64, m.n..., 3)
    thermal = zeros(Float64, m.n..., 4)
    for I in CartesianIndices(number)
        i, j, k = Tuple(I)
        r = Float64(m.r_inner) + (i - 1) * Float64(m.dx[1])
        R = Float64(m.R0) + r * cospi(2 * (j - 1) / nt)
        vol = r * R * m.elongation * (2pi)^2 * m.dx[1] / (nt * nz)
        i in (1, nr) && (vol /= 2)
        v[I] = vol
        for (pop, p) in enumerate(st.owners)
            n = 0.0
            jx, jy, jz = 0.0, 0.0, 0.0
            kv = 0.0
            for mark in eachindex(p.weight)
                weight = Float64(p.weight[mark]) / vol
                for c = 1:3
                    delta = Float64(p.x[c][mark]) - (I[c] - 1) * Float64(m.dx[c])
                    c > 1 && (delta -= round(delta))
                    weight *= max(0, 1 - abs(delta) / Float64(m.dx[c]))
                end
                u = ntuple(c -> Float64(p.v[c][mark]), 3)
                n += weight
                jx += weight * u[1]
                jy += weight * u[2]
                jz += weight * u[3]
                kv += weight * sum(abs2, u)
            end
            number[I] += p.q * n
            Ji[I, 1] += p.q * jx
            Ji[I, 2] += p.q * jy
            Ji[I, 3] += p.q * jz
            thermal[I, 2pop-1] = n
            thermal[I, 2pop] = n > 0 ? p.m * (kv - (jx^2 + jy^2 + jz^2) / n) / 3 : 0
        end
    end
    err = maximum(abs, number .- st.fields.n)
    current_err = maximum(c -> maximum(abs, Ji[:, :, :, c] .- st.fields.Ji[c]), 1:3)
    tol = eltype(st.fields.n) === Float64 ? 5e-12 : 3e-5
    @test err < tol && current_err < tol
    # Integrate along radial lines in R,Z with a direct flux derivative.
    di = inertial_length(PlasmaUnits(A.source_n[2], 1.0, 2A.mp, A.e, 4e-7 * pi, A.light))
    means = zeros(5)
    measure = 0.0
    for j = 0:63
        sn, cs = sincospi(2j / 64)
        rho = A.bisect(y -> A.flux(A.radius0 + cs * y, -sn * y) - A.launch_label, 0.0, 0.26)
        R = A.radius0 + rho * cs
        Z = -rho * sn
        X = (R^2 - A.radius0^2) / 2
        Y = R * Z / A.kappa
        jac = R * rho / (X * R * cs + Y * (Z * cs - R * sn) / A.kappa)
        r = hypot(R - A.radius0, Z / A.kappa)
        u = (r / di - m.r_inner) / m.dx[1]
        theta = mod(atan(Z / A.kappa, R - A.radius0) / (2pi), 1.0) * nt
        measure += jac
        for I in CartesianIndices(number)
            i, t, _ = Tuple(I)
            du = abs(u - (i - 1))
            da = abs(theta - (t - 1))
            frac = max(1 - du, 0) * max(1 - min(da, nt - da), 0) * jac / nz
            for c = 1:4
                means[c] += frac * thermal[I, c]
            end
            means[5] += frac * st.fields.pe[I]
        end
    end
    x = means ./ measure
    kev = 1 / (1e3 * 4e-7 * pi * A.source_n[2] * A.e)
    ne = x[1] + 2 * x[3]
    samples =
        (n = (x[3], ne, x[1]) .* A.source_n[2], T = (x[4] / x[3], x[5] / ne, x[2] / x[1]) .* kev)
    return (; samples, v, err, current_err, tol)
end
function check_dose(st, n, profile, full)
    d = toroidal_annulus_diagnostics(st)
    e, i = d.rf_heating, d.ion_rf_heating
    @test iszero(d.accounting_defect)
    @test d.step == n && d.time == sum(DURATIONS[1:n]) * HSTEP
    # Direct antiderivatives of the independent ramps, capped at depletion.
    z = Q(d.time) / Q(HSTEP)
    egain = z < 1 ? z^2 / 2 : z < 3 ? z - 1 // 2 : z <= 6 ? 4 - (6 - z)^2 / 6 : Q(4)
    igain = z < 2 ? z / 2 + z^2 / 8 : z <= 5 ? 3 - (5 - z)^2 / 6 : Q(3)
    @test e.cumulative_launch_energy == min(egain, Q(3)) * LAUNCH_E * Q(HSTEP)
    @test i.cumulative_debit == min(igain, Q(9 // 4)) * LAUNCH_I * Q(HSTEP)
    @test e.cumulative_launch_energy ==
          e.cumulative_work +
          e.cumulative_outside_absorbed_energy +
          e.cumulative_unabsorbed_residual
    @test i.cumulative_debit ==
          sum(r -> sum(r.cumulative_absorption), i.receivers) +
          i.cumulative_other_species_absorption +
          i.cumulative_unallocated_launch
    @test e.launch_reservoir.remaining_energy + e.cumulative_launch_energy == 3LAUNCH_E * Q(HSTEP)
    @test i.launch_reservoir.remaining_energy + i.cumulative_debit ==
          Q(9 // 4) * LAUNCH_I * Q(HSTEP)
    @test [r.population for r in i.receivers] == [2, 1]
    for r in i.receivers
        @test r.total_pending + r.cumulative_work.ideal == r.cumulative_absorption.mapped
        @test r.cumulative_work.storage_residual ==
              r.cumulative_work.stored - r.cumulative_work.ideal
        @test all(>=(0), r.pending_energy)
        if r.gain_one_node_power !== nothing
            @test r.last_absorption.mapped == 3 * i.last_exposure * sum(r.gain_one_node_power)
        end
    end
    @test d.energy.total - d.initial_energy ==
          d.cumulative_controller_work +
          d.cumulative_rk_defect +
          e.cumulative_stage_defect +
          e.cumulative_work +
          sum(r -> r.cumulative_work.stored, i.receivers)
    actual = map(material, st.owners)
    @test sum(x -> x.kinetic, actual) == d.energy.kinetic
    @test sum(x -> x.charge, actual) == sum(d.charge)
    if e.last_launch_energy > 0
        es = only(e.opening_density_and_temperature)
        @test maximum(abs, es ./ (profile.samples.n[2], profile.samples.T[2]) .- 1) < profile.tol
        source = Float64.(e.gain_one_power_density)
        @test abs(
            sum(profile.v .* source) * Float64(e.last_launch_energy / LAUNCH_E / e.last_work) - 1,
        ) < profile.tol
    else
        @test isempty(e.opening_density_and_temperature) && e.gain_one_power_density === nothing
    end
    if i.last_debit > 0
        is = only(i.opening_density_and_temperatures)
        sample = (is.ions[1], is.electrons, is.ions[2])
        ns = map(a -> a.number_density_m3, sample)
        ts = map(a -> a.temperature_kev, sample)
        @test maximum(abs, ns ./ profile.samples.n .- 1) < profile.tol
        @test maximum(abs, ts ./ profile.samples.T .- 1) < profile.tol
        if n == 1
            oracle = ref(full, A.corrected(ns, ts, true))
            shares = map(r -> Float64(sum(r.last_absorption) / i.last_debit) / IGAIN, i.receivers)
            err =
                (
                    shares[1],
                    Float64(i.last_other_species_absorption / i.last_debit) / IGAIN,
                    shares[2],
                ) .- oracle.fractions
            es = only(e.opening_density_and_temperature)
            ecorr = A.corrected(
                Base.setindex(A.source_n, es[1], 2),
                Base.setindex(A.source_T, es[2], 2),
                false,
            )
            electron_ref = ref(full, ecorr)
            eerr =
                Float64((e.last_work + e.last_outside_absorbed_energy) / e.last_launch_energy) /
                EGAIN - electron_ref.fractions[2]
            println((; full, kind = :live, err, eerr, ns, ts, oracle))
            @test maximum(abs, err) < 2e-7 && abs(eerr) < 2e-7
            @test all(>(0), shares)
        end
    else
        @test isempty(i.opening_density_and_temperatures) &&
              all(r -> r.gain_one_node_power === nothing, i.receivers)
    end
    println((;
        n,
        full,
        electron = Float64(e.cumulative_work),
        ion = map(r -> Float64(r.cumulative_work.stored), i.receivers),
        current = profile.current_err,
        density = profile.err,
        rss = Sys.maxrss(),
    ))
    flush(stdout)
end
include("groups.jl")
function endpoint(st, control)
    d = toroidal_annulus_diagnostics(st)
    r = toroidal_annulus_diagnostics(control)
    @test same(d.last_report.stages, r.last_report.stages)
    @test same(d.fields.pe, r.fields.pe) && same(d.beta, r.beta)
    @test d.fields.Ji != r.fields.Ji
    for receiver in d.ion_rf_heating.receivers
        j = receiver.population
        p, q = st.owners[j], control.owners[j]
        @test same(p.x, q.x) && same(p.weight, q.weight)
        x, y = material(p), material(q)
        @test x.charge == y.charge
        work = receiver.last_work
        @test x.momentum .- y.momentum == work.cartesian_momentum_residual
        @test x.kinetic - y.kinetic == work.stored
        validate_group(q, p, st.mesh, receiver, d.ion_rf_heating.last_exposure)
    end
end

function run(cfg, mode)
    T, full, _ = cfg
    base = joinpath(OUT, "a190-" * string(T))
    raw = base * ".raw"
    arc = base * ".arc"
    final = base * ".final"
    if mode == "read"
        for (restore, file) in ((load_checkpoint!, raw), (load_archive!, arc))
            st = simulation(cfg...)
            sample = @timed restore(st, file)
            @test same(H._checkpoint_state(st), deserialize(raw))
            println((; cfg, file, sample.time, sample.bytes, rss = Sys.maxrss()))
            for j = 3:length(DURATIONS)
                before = physical(st)
                step!(st, st.owners, HSTEP * DURATIONS[j])
                check_dose(st, j, before, full)
            end
            @test same(H._checkpoint_state(st), deserialize(final))
        end
        return
    end
    control = simulation(cfg...; ions = false)
    dry = simulation(cfg...; dry = true)
    off = simulation(cfg...; electrons = false, ions = false)
    bad = simulation(cfg...; bad = true)
    old = H._checkpoint_state(bad)
    @test_throws ArgumentError step!(bad, bad.owners, HSTEP)
    @test same(H._checkpoint_state(bad), old)
    for sim in (control, dry, off)
        step!(sim, sim.owners, HSTEP)
    end
    @test same(dry.fields, off.fields) && same(dry.owners, off.owners) && same(dry.beta, off.beta)
    st = simulation(cfg...)
    for j in eachindex(DURATIONS)
        before = physical(st)
        cost = @timed step!(st, st.owners, HSTEP * DURATIONS[j])
        println((; cfg, j, cost.time, cost.bytes))
        check_dose(st, j, before, full)
        if j == 1
            endpoint(st, control)
        elseif j == 2
            save_checkpoint(raw, st)
            archive_run(arc, st)
            intact = deserialize(raw)
            prior = read(raw)
            @test same(intact, H._checkpoint_state(st))
            @test_throws ArgumentError step!(st, st.owners, -HSTEP)
            step!(st, st.owners, 0)
            @test same(intact, H._checkpoint_state(st))
            entry = first(st.ion_rf_phase.receivers).pending
            stored = entry[1]
            entry[1] += 1 // 16
            @test_throws ArgumentError save_checkpoint(raw, st)
            @test read(raw) == prior
            entry[1] = stored
            @test same(intact, H._checkpoint_state(st))
            changed = deepcopy(intact)
            changed.ion_rf_phase.moments[1, 1] *= 11 // 10
            serialize(base * ".bad", changed)
            refusal = @timed @test_throws ArgumentError load_checkpoint!(st, base * ".bad")
            println((;
                cfg,
                region = :stale_refusal,
                refusal.time,
                refusal.bytes,
                refusal.gctime,
                rss = Sys.maxrss(),
            ))
            flush(stdout)
            @test same(intact, H._checkpoint_state(st))
        end
    end
    save_checkpoint(final, st)
    println((;
        raw = filesize(raw),
        arc = filesize(arc),
        final = filesize(final),
        rss = Sys.maxrss(),
    ))
end
@assert VERSION == v"1.13.5" && Threads.nthreads() == 1 && BLAS.get_num_threads() == 1
@assert startswith(pathof(H), pwd()) && !haskey(ENV, "PMI_RANK")
println((; VERSION, path = pathof(H), blas = BLAS.get_num_threads(), threads = Threads.nthreads()))
mode = isempty(ARGS) ? "write" : only(ARGS)
@testset verbose = true "A190 independent multispecies RF $mode" begin
    if mode in ("write", "solo")
        @testset "Stand-alone SI $full" for full in (false, true)
            standalone(full, full ? Float64 : Float32)
        end
    end
    if mode in ("write", "live", "read")
        @testset "Simultaneous live $cfg" for cfg in POLICY
            run(cfg, mode)
        end
    end
end


mode in ("write", "joint") && include("joint.jl")
