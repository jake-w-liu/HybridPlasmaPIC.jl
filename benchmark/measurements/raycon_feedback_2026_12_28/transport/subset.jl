using HybridPlasmaPIC, Test, LinearAlgebra, Serialization
const H = HybridPlasmaPIC
const R = H.Raycon
const Q = Rational{BigInt}
const h = 1 / 2048
const mapping = (4 => 1, 2 => 3, 1 => 2)
const selected = (4 => 1, 2 => 3)
const sched = (times = (0.0, h, 1.5h, 2h, 4h), gains = (1.0, 1.0, 0.5, 0.0, 0.0))
const dir = mkpath(abspath(ARGS[2]))
const output = joinpath(dir, "triple")
function prepare(mode = :joint; coeff = 0.5)
    T = Float64
    prob = R.RayconProblem(;
        eq = R.cmod_parameters().eq,
        amass = [2.0, 4.0, 1 / 1836, 2.0],
        acharge = [1.0, 2.0, -1.0, 1.0],
        n0 = [0.25, 0.25, 1.0, 0.25] .* 1e20,
        na = fill(0.9, 4),
        nb = ones(4),
        t0 = fill(3.0, 4),
        ta = fill(0.9, 4),
        tb = ones(4),
        freq = 60e6,
        kphi = -10.0,
    )
    units = PlasmaUnits(.856e20, 1.0, 2prob.cnst.mp, prob.cnst.e, 4e-7 * pi, prob.cnst.c)
    di = inertial_length(units)
    mesh = ToroidalAnnulusGrid(
        (3, 5, 3);
        R0 = 0.67 / di,
        r_inner = 0.04 / di,
        r_outer = 0.14 / di,
        elongation = 1.6,
        T,
    )
    front =
        (s = 0.4, theta = 0.001, kr = -31.5di, kz = 0.0, max_conversions = 0, sigma_span = 0.008)
    flux = (flux_surfaces = (0.4,), blend_span = (0.1, 0.7), poloidal_samples = 64)
    exposure = (power_envelope = sched, launch_energy = 5h / 16, deposition = :midpoint)
    rf_heating = raycon_annulus_heating(
        mesh,
        units,
        prob;
        electron_species = 3,
        electron_power = 0.25,
        feedback = (; flux..., deposition_scale = 0.5),
        front...,
        exposure...,
    )
    options = (;
        ion_power = 0.25,
        deposition_scale = coeff,
        feedback = (; flux..., ion_populations = mapping),
        front...,
        exposure...,
    )
    ion_rf_heating = if mode === :joint
        raycon_annulus_ion_heating(mesh, units, prob, selected; options...)
    elseif mode === :single
        raycon_annulus_ion_heating(mesh, units, prob; ion_species = 4, population = 1, options...)
    else
        nothing
    end
    pe = 2.568 * 1000 * units.e * units.mu0 * units.n0 / units.B0^2
    ions = map((1, 1, 2), (1, 1, 2), (0.2, 0.3, 0.25), (1.1, 1.25, 0.9)) do q, m, n, t
        p = ParticleSet{3,T}(120; q, m)
        load_toroidal_annulus_cold!(p, mesh; number_density = n, particles_per_cell = (2, 1, 2))
        sign = (-1) .^ floor.(Int, 2 .* p.x[3] ./ mesh.dx[3])
        for v in p.v
            v .= sqrt(t * pe / m) .* sign
        end
        p
    end
    beta0 = toroidal_annulus_vacuum_flux(mesh; strength = 1.0)
    walls = (
        particle_boundary = :mixed,
        wall_laws = (
            inner = (law = :restitution, coefficient = 0.5),
            outer = (law = :thermal, temperature = 1 / 32, seed = 437),
        ),
    )
    return init!(
        ToroidalAnnulusHybridPIC(
            mesh,
            collect(ions);
            beta0,
            pe0 = fill(pe, mesh.n),
            pressure_reservoir = (pe, pe),
            rf_heating,
            ion_rf_heating,
            walls...,
        ),
    )
end
function same(@nospecialize(a), @nospecialize(b))
    a === b && return true
    typeof(a) === typeof(b) || return false
    a isa AbstractArray && return axes(a) == axes(b) && all(i -> same(a[i], b[i]), eachindex(a, b))
    (a isa Union{Number,Symbol,Type,AbstractString} || isbitstype(typeof(a))) &&
        return isequal(a, b)
    return all(i -> same(getfield(a, i), getfield(b, i)), 1:nfields(a))
end
stepx!(st, d) = step!(st, st.owners, d)
function observe(st, k)
    d = toroidal_annulus_diagnostics(st)
    e, i = d.rf_heating, d.ion_rf_heating
    @test iszero(d.material.wall_heat)
    @test d.observed_endpoint == d.last_endpoint || same(d.observed_endpoint, d.last_endpoint)
    @test [r.population for r in i.receivers] == [3, 1]
    @test [r.ray_species for r in i.receivers] == [2, 4]
    @test e.electron_species == i.electron_ray_species == 3
    @test iszero(d.accounting_defect)
    @test maximum(abs, d.grid_boundary_trace.current_closure_defect) < 1e-12
    @test e.cumulative_launch_energy ==
          i.cumulative_debit ==
          (k == 0 ? 0 : k == 1 ? Q(h) / 4 : 5Q(h) / 16)
    @test e.launch_reservoir.remaining_energy ==
          i.launch_reservoir.remaining_energy ==
          (5Q(h) / 16 - i.cumulative_debit)
    @test sum(r -> sum(values(r.cumulative_absorption)), i.receivers) +
          i.cumulative_other_species_absorption +
          i.cumulative_unallocated_launch == i.cumulative_debit
    @test e.cumulative_work +
          e.cumulative_outside_absorbed_energy +
          e.cumulative_unabsorbed_residual == e.cumulative_launch_energy
    for r in i.receivers
        @test r.cumulative_absorption.mapped == r.cumulative_work.ideal + sum(r.pending_energy)
        @test r.cumulative_work.stored ==
              r.cumulative_work.ideal + r.cumulative_work.storage_residual
    end
    @test d.energy.total - d.initial_energy ==
          d.cumulative_controller_work +
          e.cumulative_stage_defect +
          e.cumulative_work +
          d.cumulative_rk_defect +
          sum(r -> r.cumulative_work.stored, i.receivers)
    @test all(j -> d.charge[j] == sum(Q.(st.owners[j].weight)) * Q(st.owners[j].q), 1:3)
    if k == 1 || k == 2
        samples = only(i.opening_density_and_temperatures)
        @test [r.population for r in samples.ions] == [2, 3, 1]
        @test samples.electrons.number_density_m3 ≈
              sum(row -> row.number_density_m3 * (row.population == 3 ? 2 : 1), samples.ions) rtol =
            3eps()
    else
        @test isempty(i.opening_density_and_temperatures)
        @test isempty(e.opening_density_and_temperature)
    end
    println((
        k = k,
        time = st.time,
        launch = Float64(i.cumulative_debit),
        work = [Float64(r.cumulative_work.stored) for r in i.receivers],
        other = Float64(i.cumulative_other_species_absorption),
    ))
    return d
end
function measured(label, op)
    data = @timed op()
    println((label = label, t = data.time, bytes = data.bytes, gc = data.gctime))
    return data.value
end
function trial(write)
    @testset "A180 joint launch subset, charge-weighted pressure, clocks and persistence" begin
        if write
            st = measured("setup", prepare)
            observe(st, 0)
            b = H._checkpoint_state(st)
            stepx!(st, 0.0)
            @test same(b, H._checkpoint_state(st))
            x = prepare(:joint; coeff = 2.0)
            b = H._checkpoint_state(x)
            @test_throws "exceeds the calibrated launch" stepx!(x, h)
            @test same(b, H._checkpoint_state(x))
            measured("advance", () -> stepx!(st, h))
            d = measured("diagnostic", () -> observe(st, 1))
            c = prepare(:single)
            stepx!(c, h)
            eonly = prepare(:none)
            stepx!(eonly, h)
            @test same(eonly.fields.pe, st.fields.pe)
            @test same(eonly.beta, st.beta)
            @test same(st.owners[1].v, c.owners[1].v)
            @test same(st.owners[2].v, eonly.owners[2].v)
            @test same(c.owners[3].v, eonly.owners[3].v)
            z = toroidal_annulus_diagnostics(c).ion_rf_heating
            @test last(d.ion_rf_heating.receivers).gain_one_node_power == z.gain_one_node_power
            @test z.last_other_species_absorption ==
                  d.ion_rf_heating.last_other_species_absorption +
                  sum(values(first(d.ion_rf_heating.receivers).last_absorption))
            @test z.last_unallocated_launch == d.ion_rf_heating.last_unallocated_launch
            @test d.ion_rf_heating.last_other_species_absorption > 0
            @test all(r -> r.cumulative_work.stored > 0, d.ion_rf_heating.receivers)
            d.ion_rf_heating.receivers[1].pending_energy[1] += 1
            @test d.ion_rf_heating.receivers[1].pending_energy !=
                  st.ion_rf_phase.receivers[1].pending
            measured("raw save", () -> save_checkpoint(output * ".raw", st))
            measured("archive save", () -> archive_run(output * ".arc", st))
            for (k, dt) in enumerate((h / 2, h, 2h))
                stepx!(st, dt)
                observe(st, k + 1)
            end
            serialize(output * ".end", H._checkpoint_state(st))
        else
            ref = deserialize(output * ".end")
            for (reader, suffix) in ((load_checkpoint!, ".raw"), (load_archive!, ".arc"))
                st = prepare()
                measured("restore" * suffix, () -> reader(st, output * suffix))
                observe(st, 1)
                for (k, dt) in enumerate((h / 2, h, 2h))
                    stepx!(st, dt)
                    observe(st, k + 1)
                end
                @test same(H._checkpoint_state(st), ref)
            end
        end
    end
    println((
        peak_bytes = Sys.maxrss(),
        raw = filesize(output * ".raw"),
        archive = filesize(output * ".arc"),
    ))
end
println((
    version = VERSION,
    threads = Threads.nthreads(),
    blas = BLAS.get_num_threads(),
    pkg = pathof(H),
))
trial(ARGS[1] == "write")
