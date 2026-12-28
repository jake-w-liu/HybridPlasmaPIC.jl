function same(x, y)
    typeof(x) === typeof(y) || return false
    x === y && return true
    if x isa AbstractArray
        return axes(x) == axes(y) && all(i -> same(x[i], y[i]), eachindex(x, y))
    end
    if x isa Union{Number,Symbol,Type,AbstractString} || isbitstype(typeof(x))
        return isequal(x, y)
    end
    all(i -> same(getfield(x, i), getfield(y, i)), 1:nfields(x))
end
function jointcase(T, dep)
    units = u()
    di = inertial_length(units)
    problem = constructor(units; amass = [1 / 1836, 1.5, 3.0], mix = true)
    mesh = ToroidalAnnulusGrid(
        (3, 5, 3);
        R0 = 0.67 / di,
        r_inner = 0.04 / di,
        r_outer = 0.14 / di,
        elongation = 1.6,
        T,
    )
    dt = T(1 / 1024)
    envelope = (times = (0, dt, 2dt, 4dt), gains = (0, 2, 1, 0))
    surface = (flux_surfaces = (0.4,), blend_span = (0.1, 0.7), poloidal_samples = 64)
    targets = (2 => 1, 3 => 2)
    launch = (;
        s = 0.4,
        theta = 0.001,
        kr = -31.5di,
        kz = 0.0,
        sigma_span = 0.001,
        max_conversions = 0,
        power_envelope = envelope,
        launch_energy = 3dt / 8,
        deposition = dep,
    )
    eheat = raycon_annulus_heating(
        mesh,
        units,
        problem;
        launch...,
        electron_species = 1,
        electron_power = 1 / 4,
        feedback = (; surface..., deposition_scale = 0.5),
    )
    iheat = raycon_annulus_ion_heating(
        mesh,
        units,
        problem,
        targets;
        launch...,
        ion_power = 1 / 4,
        deposition_scale = 0.5,
        feedback = (; surface..., ion_populations = targets),
    )
    @test getproperty.(iheat.receivers, :mass) == T[1.5, 3.0]
    beta0 = toroidal_annulus_vacuum_flux(mesh; strength = 1.0)
    Te = 3 * 0.856 * 1000 * units.e * units.mu0 * units.n0 / units.B0^2
    pe = T(Te * 0.856)
    function make(mass = 3.0)
        ions = map(((1.0, 1.5, 0.428), (2.0, mass, 0.214))) do (q, m, n)
            p = ParticleSet{3,T}(120; q, m)
            load_toroidal_annulus_cold!(p, mesh; number_density = n, particles_per_cell = (2, 1, 2))
            signs = (-1) .^ floor.(Int, 2 .* p.x[3] ./ mesh.dx[3])
            for v in p.v
                v .= sqrt(T(Te / m)) .* signs
            end
            p
        end
        pops = collect(ions)
        st = ToroidalAnnulusHybridPIC(
            mesh,
            pops;
            beta0,
            pe0 = fill(pe, mesh.n),
            pressure_reservoir = (pe, pe),
            rf_heating = eheat,
            ion_rf_heating = iheat,
        )
        init!(st, pops)
        return st, pops
    end
    @test_throws "charge and mass differ" make(nextfloat(T(3)))
    run = make()
    step!(run..., dt)
    function good(st, charged)
        rep = toroidal_annulus_diagnostics(st...)
        el = rep.rf_heating
        ion = rep.ion_rf_heating
        @test iszero(rep.accounting_defect)
        @test el.cumulative_launch_energy == ion.cumulative_debit == charged
        @test 0 < el.cumulative_work <= charged
        @test el.cumulative_work +
              el.cumulative_outside_absorbed_energy +
              el.cumulative_unabsorbed_residual == charged
        @test sum(r -> sum(r.cumulative_absorption), ion.receivers) +
              ion.cumulative_other_species_absorption +
              ion.cumulative_unallocated_launch == charged
        for r in ion.receivers
            @test r.cumulative_work.ideal + r.total_pending == r.cumulative_absorption.mapped > 0
        end
    end
    good(run, Q(dt) / 4)
    mktempdir() do dir
        raw = joinpath(dir, "rf.raw")
        arc = joinpath(dir, "rf.arc")
        save_checkpoint(raw, run...)
        archive_run(arc, run...)
        b = make()
        d = make()
        load_checkpoint!(b..., raw)
        load_archive!(d..., arc)
        @test same(H._checkpoint_state(run...), H._checkpoint_state(b...))
        @test same(H._checkpoint_state(run...), H._checkpoint_state(d...))
        costs = []
        for i = 2:4
            cost = @timed step!(run..., dt)
            push!(costs, (cost.time, cost.bytes))
            for branch in (b, d)
                step!(branch..., dt)
                @test same(H._checkpoint_state(run...), H._checkpoint_state(branch...))
            end
            good(run, 3Q(dt) / 8)
            if i > 2
                @test isempty(first(run).rf_feedback.samples)
                @test isempty(first(run).ion_rf_phase.moments)
            end
        end
        @show T dep filesize(raw) filesize(arc) costs Sys.maxrss()
        flush(stdout)
    end
end
function extra()
    problem = cmod_parameters()
    result = trace_rays(
        problem;
        s = 0.4,
        theta = 0.001,
        kr = -31.5,
        kz = 0.0,
        sigma_span = 0.02,
        amplitude = true,
    )
    for w in result.amplitude
        @show w.status w.nmaslov length(w.inkspace) count(
            i -> w.inkspace[i] != w.inkspace[i-1] && w.sigma[i] != w.sigma[i-1],
            2:length(w.sigma),
        )
    end
    mesh = ToroidalAnnulusGrid((3, 5, 3); R0 = 2.0, r_inner = 0.25, r_outer = 0.5)
    sigma = [0.0, 1.0, 2.0]
    y = [2.3 2.4 2.5; 0.0 0.0 0.0; 0.0 0.0 0.0; 0.0 0.0 0.0]
    dep = [0.0 0.05 0.1; 0.0 0.1 0.2; 0.0 0.02 0.05]
    for (inkspace, nmaslov) in
        (([false, true, true], 0), ([false, false, false], 1), ([false, true, false], 2))
        ray = (; status = :end_of_span, sigma, y)
        supplied = (; rays = [ray], amplitude = [(; ray..., dep, inkspace, nmaslov)])
        try
            el = raycon_annulus_heating(
                mesh,
                problem,
                supplied;
                electron_species = 1,
                electron_power = 1 / 4,
            )
            @show inkspace nmaslov el.annulus_power
        catch err
            @show err
        end
    end
    flat = R.RayconProblem(;
        problem.eq,
        problem.amass,
        problem.acharge,
        problem.n0,
        problem.nb,
        problem.t0,
        problem.tb,
        problem.freq,
        problem.kphi,
        na = zeros(3),
        ta = zeros(3),
    )
    try
        y = launch_ray(flat; s = 0.97, theta = 4.5, kr = -31.5, kz = 0.0)
        @show y integrate_ray(flat, y, 0, 0.01; detect_conversion = false).status
    catch err
        @show err
    end
    flush(stdout)
end
extra()
@testset "Joint normalized RF dose and restart" begin
    for (T, dep) in ((Float64, :midpoint), (Float32, :resolved))
        @testset "$T $dep" begin
            jointcase(T, dep)
        end
    end
end
