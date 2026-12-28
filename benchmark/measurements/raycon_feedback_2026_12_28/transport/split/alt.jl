using HybridPlasmaPIC, LinearAlgebra, Test, Serialization
@assert VERSION == v"1.13.5" && Threads.nthreads() == 1 && BLAS.get_num_threads() == 1
const H = HybridPlasmaPIC
const R = H.Raycon
const Q = Rational{BigInt}
const h = 1 / 16384
const amplitude_log = -10.0
const pe = 0.25
include("si55.jl")
include_string(
    @__MODULE__,
    "function agrees(" * split(
        split(read("benchmark/raycon_history.jl", String), "function agrees(")[2],
        "function advance!(",
    )[1],
)
function config()
    p = R.RayconProblem(;
        eq = R.cmod_parameters().eq,
        amass = [1 / 1836, 2.0],
        acharge = [-1.0, 1.0],
        n0 = fill(1e20, 2),
        na = fill(0.9, 2),
        nb = ones(2),
        t0 = [3.5, 2.4],
        ta = fill(0.9, 2),
        tb = ones(2),
        freq = 55.5e6,
        kphi = 12.25,
    )
    u = PlasmaUnits(1e20 * (1 - 0.9 * 0.4^2), 1.0, 2p.cnst.mp, p.cnst.e, 4e-7 * pi, p.cnst.c)
    di = inertial_length(u)
    m = ToroidalAnnulusGrid(
        (3, 5, 3);
        R0 = 0.67 / di,
        r_inner = 0.04 / di,
        r_outer = 0.14 / di,
        elongation = 1.6,
        T = Float64,
    )
    opts = (
        s = 0.4,
        theta = 0.037,
        kr = -31.5di,
        kz = 0.0,
        sigma_span = 0.008,
        max_conversions = 0,
        lnE20 = amplitude_log,
        rtol = 1e-9,
        atol = 1e-10,
    )
    trace = R.trace_rays(u, p; opts..., amplitude = true)
    @test only(trace.rays).status === only(trace.amplitude).status === :end_of_span
    return (; p, u, m, trace, opts)
end
function sources(cfg; deposition = :resolved)
    (; p, u, m, trace, opts) = cfg
    pulse = (times = (0, 2h, 4h), gains = (0, 1, 0))
    rf_heating = raycon_annulus_heating(
        m,
        p,
        trace;
        electron_species = 1,
        electron_power = 12.0,
        launch_energy = 15h,
        power_envelope = pulse,
        deposition,
    )
    ion_rf_heating = raycon_annulus_ion_heating(
        m,
        u,
        p,
        trace;
        ion_species = 2,
        population = 1,
        ion_power = 16.0,
        launch_energy = 20h,
        power_envelope = pulse,
        deposition,
        deposition_scale = exp(-amplitude_log),
    )
    return (; rf_heating, ion_rf_heating)
end
function fresh(cfg, src)
    m = cfg.m
    p = ParticleSet{3,Float64}(240; q = 1, m = 1)
    load_toroidal_annulus_cold!(p, m; number_density = 1.0, particles_per_cell = (2, 2, 2))
    beta0 = toroidal_annulus_vacuum_flux(m; strength = 1.0)
    st = ToroidalAnnulusHybridPIC(
        m,
        [p];
        beta0,
        pe0 = fill(pe, m.n),
        pressure_reservoir = (pe, pe),
        src...,
    )
    return init!(st, [p])
end
function advance(st)
    step!(st, st.owners, h)
    return toroidal_annulus_diagnostics(st)
end
function checkcase(c, src)
    a = only(c.trace.amplitude)
    fine, coarse = map(n -> RayconReference.integrate((0.0, 0.0, 0.0, 0.0), n), (2097152, 1048576))
    println((;
        coarse,
        fine,
        tube = a.dep[:, end] ./ exp(amplitude_log),
        powerleft = exp(last(a.lnP) - amplitude_log),
    ))
    @test abs(fine.electron + fine.ion + fine.left - 1) < 2e-8
    @test maximum(
        k -> abs(getproperty(fine, k) - getproperty(coarse, k)),
        (:electron, :ion, :mapped_electron, :mapped_ion),
    ) <= 2e-8
    @test abs(a.dep[1, end] / exp(amplitude_log) - fine.electron) <= 2e-7
    @test abs(a.dep[2, end] / exp(amplitude_log) - fine.ion) <= 2e-7
    @test abs(exp(last(a.lnP) - amplitude_log) + sum(a.dep[:, end]) / exp(amplitude_log) - 1) <
          8e-15
    for policy in (:midpoint, :resolved)
        res = @timed sources(c; deposition = policy)
        e, i = res.value
        em = Float64(e.annulus_power / 12) * fine.electron
        im = Float64(i.annulus_power / 16)
        println((;
            policy,
            em,
            im,
            err = (em - fine.mapped_electron, im - fine.mapped_ion),
            res.time,
            res.bytes,
            peak = Sys.maxrss(),
        ))
        @test all(>=(0), e.density) && all(>=(0), i.node_power)
        @test 3sum(i.node_power) == i.annulus_power
        @test (i.annulus_power + i.outside_power) == 16 * Q(exp(-amplitude_log)) * Q(a.dep[2, end])
        @test max(abs(em - fine.mapped_electron), abs(im - fine.mapped_ion)) <=
              (policy == :resolved ? 7e-5 : 0.04)
    end
    flush(stdout)
end
function independent(st, d)
    p = only(st.owners)
    m = st.mesh
    charge = sum(Q.(p.weight))
    kin = sum(Q(p.weight[a]) * sum(Q(v[a])^2 for v in p.v) / 2 for a in eachindex(p.weight))
    @test only(d.charge) == charge && abs(d.deposited_charge_defect) < charge / 10^12
    @test d.energy.kinetic == kin
    expected = zeros(4, m.n...)
    volts = zeros(m.n...)
    for I in CartesianIndices(volts)
        i, j, k = Tuple(I)
        r = m.r_inner + (i - 1) * m.dx[1]
        R = m.R0 + r * cospi(2 * (j - 1) / m.n[2])
        volts[I] =
            (i == 1 || i == m.n[1] ? 0.5 : 1.0) * m.dx[1] * r * R * m.elongation * (2pi)^2 /
            (m.n[2] * m.n[3])
        for a in eachindex(p.weight)
            w = p.weight[a] / volts[I]
            for c = 1:3
                q = p.x[c][a] - (I[c] - 1) * m.dx[c]
                if c > 1
                    q -= round(q)
                end
                w *= max(1 - abs(q) / m.dx[c], 0.0)
            end
            expected[1, I] += w
            for c = 1:3
                expected[1+c, I] += p.v[c][a] * w
            end
        end
    end
    errors = map(enumerate((d.fields.n, d.fields.Ji...))) do (j, q)
        maximum(abs, q .- selectdim(expected, 1, j))
    end
    @test maximum(errors) < 2e-12
    @test abs(
        sum(volts .* Float64.(d.rf_heating.power_density)) - Float64(d.rf_heating.annulus_power),
    ) < 2e-12
    if d.step == 1
        rel = abs(sum(volts .* (d.fields.pe .- pe)) / (2 / 3) / Float64(d.rf_heating.last_work) - 1)
        println((; first_pressure_error = rel, current_errors = errors))
        @test rel < 1e-4
    end
end
function ledger(st, d)
    @test d.accounting_defect == 0
    e = d.rf_heating
    i = d.ion_rf_heating
    x = i.cumulative_partition
    total = Q(h) * (1 // 4, 1, 5 // 4, 5 // 4)[d.step]
    @test e.cumulative_exposure == i.cumulative_exposure == total
    @test e.cumulative_work + e.cumulative_outside_energy == 12total
    @test e.launch_reservoir.remaining_energy + 12total == 15h
    @test x.mapped_absorption + x.outside_absorption + x.unabsorbed_residual ==
          x.launched ==
          16total
    @test x.mapped_absorption == i.cumulative_work.ideal + i.total_pending
    @test i.launch_reservoir.remaining_energy + x.launched == 20h
    @test d.energy.total - d.initial_energy ==
          e.cumulative_work +
          i.cumulative_work.stored +
          d.cumulative_controller_work +
          d.cumulative_rk_defect +
          e.cumulative_stage_defect
    @test e.cumulative_work > 0 && i.cumulative_work.ideal > 0
    independent(st, d)
    println((;
        d.step,
        work = Float64(e.cumulative_work),
        released = Float64(i.cumulative_work.ideal),
        pending = Float64(i.total_pending),
        balance = Float64(d.accounting_defect),
        peak = Sys.maxrss(),
    ))
    flush(stdout)
end
function run(mode, label)
    raw = joinpath(ENV["RAYCON_STUDY"], label * ".raw")
    arc = joinpath(ENV["RAYCON_STUDY"], label * ".arc")
    final = joinpath(ENV["RAYCON_STUDY"], label * ".final")
    println((; VERSION, location = pathof(H), mode, label))
    flush(stdout)
    c = config()
    src = sources(c)
    if mode == "write"
        checkcase(c, src)
        st = fresh(c, src)
        one = advance(st)
        ledger(st, one)
        unheated = fresh(c, (; rf_heating = src.rf_heating))
        control = advance(unheated)
        @test agrees(one.last_report.stages, control.last_report.stages)
        @test one.fields.pe == control.fields.pe && one.beta == control.beta
        @test one.fields.Ji != control.fields.Ji
        @test one.energy.kinetic - control.energy.kinetic == one.ion_rf_heating.last_work.stored
        for n = 2:4
            b = @timed advance(st)
            ledger(st, b.value)
            println((; n, seconds = b.time, bytes = b.bytes))
            if n == 2
                save_checkpoint(raw, st)
                archive_run(arc, st)
                println((; raw = filesize(raw), arc = filesize(arc)))
                state = deserialize(raw)
                @test state.schema == 86017
                @test_throws ArgumentError step!(st, st.owners, -h)
                step!(st, st.owners, 0.0)
                @test agrees(state, H._checkpoint_state(st))
            end
        end
        save_checkpoint(final, st)
    elseif mode == "read"
        for (restore!, file) in ((load_checkpoint!, raw), (load_archive!, arc))
            st = fresh(c, src)
            r = @timed restore!(st, file)
            println((; file, r.time, r.bytes, peak = Sys.maxrss()))
            @test agrees(deserialize(raw), H._checkpoint_state(st))
            for n = 3:4
                ledger(st, advance(st))
            end
            @test agrees(deserialize(final), H._checkpoint_state(st))
        end
    end
end
@testset "A185 55.5MHz" begin
    run(ARGS...)
end
