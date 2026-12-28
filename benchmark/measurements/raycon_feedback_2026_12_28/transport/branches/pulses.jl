include(joinpath(pwd(), "benchmark", "raycon_history.jl"))
const Q = Rational{BigInt}
const pulse_dt = 1 / 8192
const displacements = (1, 2, 1, 1)
const controls = ((Float32, :resolved, :specular), (Float64, :midpoint, :reject))
const e_pulse = (times = (0.0, 2pulse_dt, 4pulse_dt), gains = (0.0, 2.0, 0.0))
const i_pulse = (times = (0.0, pulse_dt, 3pulse_dt, 4pulse_dt), gains = (1.0, 1.0, 0.0, 0.0))
const settings = (flux_surfaces = (0.4,), blend_span = (0.1, 0.7), poloidal_samples = 64)
const path = joinpath(ENV["RAYCON_STUDY"], "both")

function prepare(T, deposition, boundary; electron = true, ion = true, capacity = true, bad = false)
    c = setup()
    m, _ = source(c, (3, 5, 3), T)
    opts = (;
        s = 0.4,
        theta = 0.001,
        kr = -31.5inertial_length(c.units),
        kz = 0.0,
        sigma_span = 0.008,
        max_conversions = 0,
        rtol = 1e-9,
        atol = 1e-10,
        deposition,
    )
    e =
        electron ?
        raycon_annulus_heating(
            m,
            c.units,
            c.problem;
            electron_species = 1,
            electron_power = POWER,
            launch_energy = capacity ? 3POWER * pulse_dt : 0.0,
            power_envelope = e_pulse,
            feedback = (; settings..., deposition_scale = 1 / 4),
            lnE20 = log(4.0),
            opts...,
        ) : nothing
    i =
        ion ?
        raycon_annulus_ion_heating(
            m,
            c.units,
            c.problem;
            ion_species = 2,
            population = 1,
            ion_power = POWER,
            launch_energy = capacity ? 7POWER * pulse_dt / 4 : 0.0,
            power_envelope = i_pulse,
            feedback = settings,
            lnE20 = log(0.5),
            deposition_scale = bad ? 2^12 : 2,
            opts...,
        ) : nothing
    p = ParticleSet{3,T}(120; q = 1, m = 1)
    load_toroidal_annulus_cold!(p, m; number_density = T(1), particles_per_cell = (2, 1, 2))
    phase = floor.(Int, 2 .* p.x[3] ./ m.dx[3])
    pe = c.temperature / c.kev
    for v in p.v
        v .= sqrt(pe) .* (-1) .^ phase
    end
    st = ToroidalAnnulusHybridPIC(
        m,
        [p];
        pe0 = T(pe),
        rf_heating = e,
        ion_rf_heating = i,
        particle_boundary = boundary,
    )
    return init!(st, st.owners)
end
function total(st)
    p = only(st.owners)
    masses = Q.(p.weight) .* Q(p.m)
    energy = sum(sum(masses .* Q.(v) .^ 2) for v in p.v) / 2
    impulse = map(v -> sum(masses .* Q.(v)), p.v)
    inventory = (Q(p.q) * sum(Q, p.weight), copy(p.id), copy(p.tag))
    return energy, impulse, inventory
end
function ledger(st, k)
    d = toroidal_annulus_diagnostics(st)
    e, i = d.rf_heating, d.ion_rf_heating
    T = typeof(st.time)
    ep = Q(POWER) * Q(pulse_dt) * ((1 // 2, 3, 3, 3)[k])
    ip = Q(POWER) * Q(pulse_dt) * ((1, 7 // 4, 7 // 4, 7 // 4)[k])
    @test d.step == k && d.time == pulse_dt * sum(displacements[1:k])
    @test iszero(d.accounting_defect)
    @test abs(d.deposited_charge_defect) <= max(1e-12, 8eps(T)) * only(d.charge)
    @test e.cumulative_launch_energy ==
          ep ==
          e.cumulative_work +
          e.cumulative_outside_absorbed_energy +
          e.cumulative_unabsorbed_residual
    @test e.launch_reservoir.remaining_energy == 3POWER * pulse_dt - ep
    @test e.last_launch_energy ==
          e.last_work + e.last_outside_absorbed_energy + e.last_unabsorbed_residual
    b = i.cumulative_partition
    @test b.launched == ip == b.mapped_absorption + b.outside_absorption + b.unabsorbed_residual
    @test i.launch_reservoir.remaining_energy == 7POWER * pulse_dt / 4 - ip
    @test b.mapped_absorption == i.cumulative_work.ideal + i.total_pending
    @test i.total_pending == sum(i.pending_energy)
    @test i.cumulative_work.stored == i.cumulative_work.ideal + i.cumulative_work.storage_residual
    @test d.energy.total - d.initial_energy ==
          d.cumulative_controller_work +
          e.cumulative_work +
          e.cumulative_stage_defect +
          d.cumulative_rk_defect +
          i.cumulative_work.stored
    if k <= 2
        @test e.last_work > 0 && i.last_partition.mapped_absorption > 0
        @test e.gain_one_power_density !== nothing && i.gain_one_node_power !== nothing
        n, te = only(e.opening_density_and_temperature)
        ni, ti, tpe = only(i.opening_density_and_temperatures)
        @test n ≈ ni rtol = max(1e-12, 8eps(T))
        @test te ≈ tpe rtol = max(1e-12, 8eps(T))
        # Distinct models. The electron-only launch retains the original ion profile.
        etruth = RefRay.integrate(RefRay.gains(n, te), 16384)
        itruth = RefRay.integrate(RefRay.gains(ni, tpe, ni, ti), 16384)
        de = abs(
            Float64((e.last_work + e.last_outside_absorbed_energy) / e.last_launch_energy) -
            etruth.electron,
        )
        bi = i.last_partition
        di = abs(Float64((bi.mapped_absorption + bi.outside_absorption) / bi.launched) - itruth.ion)
        @test de <= 2e-7 && di <= 2e-7
        @test 3sum(i.gain_one_node_power) * i.last_exposure == bi.mapped_absorption
        @test sum(
            I -> e.gain_one_power_density[I[1], I[2]] * d.geometry.volume[I],
            CartesianIndices(d.geometry.volume),
        ) * e.last_launch_energy == e.last_work * Q(POWER)
        println((;
            T,
            k,
            n,
            te,
            ni,
            ti,
            tpe,
            de,
            di,
            ework = Float64(e.last_work),
            iwork = Float64(i.last_work.stored),
            pending = Float64(i.total_pending),
        ))
    else
        @test iszero(e.last_launch_energy) && iszero(i.last_partition.launched)
        @test e.gain_one_power_density === nothing && i.gain_one_node_power === nothing
        @test isempty(e.opening_density_and_temperature) &&
              isempty(i.opening_density_and_temperatures)
    end
    return d
end
advance(st, k) = step!(st, st.owners, pulse_dt * displacements[k])
function check_initial(cfg)
    st, eonly, idle, dark = prepare(cfg...),
    prepare(cfg...; ion = false),
    prepare(cfg...; capacity = false),
    prepare(cfg...; electron = false, ion = false)
    inventory = last(total(st))
    open = H._checkpoint_state(st)
    step!(st, st.owners, 0)
    @test agrees(H._checkpoint_state(st), open)
    for run in (st, eonly, idle, dark)
        advance(run, 1)
    end
    @test idle.beta == dark.beta && idle.fields == dark.fields && agrees(idle.owners, dark.owners)
    E, P, I = total(st)
    E0, P0, I0 = total(eonly)
    d = ledger(st, 1)
    work = d.ion_rf_heating.last_work
    @test E - E0 == work.stored > 0
    @test map(-, P, P0) == work.cartesian_momentum_residual
    @test I == I0 == inventory
    @test st.beta == eonly.beta && st.fields.pe == eonly.fields.pe && st.fields.pe != dark.fields.pe
    @test first(st.owners).x == first(eonly.owners).x && first(st.owners).v != first(eonly.owners).v
    @test st.fields.Ji != eonly.fields.Ji
    # Diagnostic arrays must not give write access to the accepted state.
    snap = H._checkpoint_state(st)
    d.rf_heating.opening_density_and_temperature[1] = (0.0, 0.0)
    fill!(d.ion_rf_heating.gain_one_node_power, 0)
    fill!(d.ion_rf_heating.pending_energy, 0)
    @test agrees(snap, H._checkpoint_state(st))
    return st
end
function reject(cfg, st, base)
    bad = prepare(cfg...; bad = true)
    prior = H._checkpoint_state(bad)
    @test_throws "calibrated Raycon absorption exceeds" advance(bad, 1)
    @test agrees(prior, H._checkpoint_state(bad))
    source = H._checkpoint_state(st)
    for h in (NaN, Inf, -pulse_dt)
        @test_throws ArgumentError step!(st, st.owners, h)
        @test agrees(source, H._checkpoint_state(st))
    end
    for (save, suffix) in ((save_checkpoint, "raw"), (archive_run, "arc"))
        file = base * "." * suffix
        content = read(file)
        sam = st.rf_feedback.samples
        firstpair = first(sam)
        sam[1] = (firstpair[1], 1.1firstpair[2])
        @test_throws ArgumentError save(file, st)
        @test_throws ArgumentError step!(st, st.owners, 0)
        @test read(file) == content
        sam[1] = firstpair
        @test agrees(source, H._checkpoint_state(st))
    end
    for (load!, suffix) in ((load_checkpoint!, "raw"), (load_archive!, "arc"))
        file = base * "." * suffix
        @test_throws ArgumentError load!(bad, file)
        @test agrees(prior, H._checkpoint_state(bad))
        changed = deepcopy(source)
        changed.rf_feedback.samples[1] = map(x -> x * 1.01, changed.rf_feedback.samples[1])
        output = file * ".damaged"
        suffix == "raw" ? serialize(output, changed) :
        H.save_run(output, changed, H.load_archive(file).meta)
        dest = prepare(cfg...)
        opening = H._checkpoint_state(dest)
        @test_throws ArgumentError load!(dest, output)
        @test agrees(opening, H._checkpoint_state(dest))
    end
end
function test_pulse(cfg, mode)
    base = joinpath(path, string(first(cfg)))
    if mode == "write"
        st = check_initial(cfg)
        save_checkpoint(base * ".raw", st)
        archive_run(base * ".arc", st)
        reject(cfg, st, base)
        for k = 2:4
            advance(st, k)
            ledger(st, k)
        end
        serialize(base * ".end", H._checkpoint_state(st))
    else
        expected = deserialize(base * ".end")
        for (load!, suffix) in ((load_checkpoint!, "raw"), (load_archive!, "arc"))
            st = prepare(cfg...)
            load!(st, base * "." * suffix)
            @test agrees(H._checkpoint_state(st), deserialize(base * ".raw"))
            ledger(st, 1)
            for k = 2:4
                advance(st, k)
                ledger(st, k)
            end
            @test agrees(H._checkpoint_state(st), expected)
        end
    end
end
mkpath(path)
println((;
    VERSION,
    CPU = Sys.CPU_NAME,
    threads = Threads.nthreads(),
    blas = BLAS.get_num_threads(),
    source = pathof(H),
))
@testset "A182 simultaneous live pulsed channels $(only(ARGS))" begin
    @testset "$cfg" for cfg in controls
        test_pulse(cfg, only(ARGS))
    end
end
println((; peak_bytes = Sys.maxrss()))
