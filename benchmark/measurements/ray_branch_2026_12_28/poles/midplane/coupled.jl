using HybridPlasmaPIC, LinearAlgebra, Test, Serialization
BLAS.set_num_threads(1)
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
@show VERSION pathof(H) Threads.nthreads() BLAS.get_num_threads()
function same(a, b)
    typeof(a) === typeof(b) || return false
    if a isa AbstractArray
        return axes(a) == axes(b) && all(i -> same(a[i], b[i]), eachindex(a, b))
    elseif a isa Union{Number,Symbol,AbstractString,Type} || isbitstype(typeof(a))
        return isequal(a, b)
    end
    all(i -> same(getfield(a, i), getfield(b, i)), 1:nfields(a))
end
function build(T, policy)
    h = T(1 / 1024)
    power = T(1 / 8)
    c = Raycon.RayconConstants()
    u = PlasmaUnits(8.56e19, 1.0, 2c.mp, c.e, 4e-7pi, c.c)
    di = inertial_length(u)
    shaped =
        policy === :midpoint ?
        (; vertical_shift = 1 / 32, radial_shift = 1 / 32, triangularity = 1 / 32) : (;)
    mesh = ToroidalAnnulusGrid(
        (3, 5, 3);
        R0 = 0.67 / di,
        r_inner = 0.04 / di,
        r_outer = 0.14 / di,
        elongation = 1.6,
        T,
        shaped...,
    )
    prob = Raycon.RayconProblem(;
        eq = Raycon.cmod_parameters().eq,
        amass = [1 / 1836, 2.0, 4.0],
        acharge = [-1.0, 1.0, 2.0],
        n0 = [1e20, 5e19, 2.5e19],
        na = fill(0.9, 3),
        nb = ones(3),
        t0 = fill(3.0, 3),
        ta = fill(0.9, 3),
        tb = ones(3),
        freq = 60e6,
        kphi = -10.0,
    )
    surface = (; flux_surfaces = (0.36, 0.43), blend_span = (0.22, 0.68), poloidal_samples = 24)
    common = (;
        s = 0.4,
        theta = 0.001,
        kr = -31.5di,
        kz = 0.0,
        sigma_span = 0.008,
        max_conversions = 0,
        deposition = policy,
        launch_energy = 11h / 32,
    )
    er = raycon_annulus_heating(
        mesh,
        u,
        prob;
        common...,
        electron_species = 1,
        electron_power = power,
        power_envelope = (times = (0, h, 3h, 5h), gains = (1, 2, 0, 0)),
        feedback = (; surface..., deposition_scale = 0.8),
    )
    mapping = (3 => 1, 2 => 2)
    ir = raycon_annulus_ion_heating(
        mesh,
        u,
        prob,
        mapping;
        common...,
        ion_power = power,
        deposition_scale = 0.8,
        power_envelope = (times = (0, 2h, 3h, 5h), gains = (0, 2, 1, 0)),
        feedback = (; surface..., ion_populations = mapping),
    )
    pe = T(0.856 * 3000 * c.e * u.mu0 * u.n0 / u.B0^2)
    cells = ParticleSet{3,T}[]
    for (q, m, n) in ((2, 2, 0.25), (1, 1, 0.5))
        p = ParticleSet{3,T}(120; q, m)
        load_toroidal_annulus_cold!(p, mesh; number_density = T(n), particles_per_cell = (2, 1, 2))
        signs = T.((-1) .^ floor.(Int, 2 .* p.x[3] ./ mesh.dx[3]))
        for j = 1:3
            p.v[j] .= signs .* T(sqrt(pe / m))
        end
        push!(cells, p)
    end
    beta0 = toroidal_annulus_vacuum_flux(mesh; strength = 1.0)
    state = ToroidalAnnulusHybridPIC(
        mesh,
        cells;
        beta0,
        pe0 = fill(pe, mesh.n),
        pressure_reservoir = (pe, pe),
        rf_heating = er,
        ion_rf_heating = ir,
    )
    init!(state, cells)
    state, cells
end
function audit(st, pops)
    k = st.step
    budget = toroidal_annulus_diagnostics(st, pops)
    @test iszero(budget.accounting_defect)
    e, i = budget.rf_heating, budget.ion_rf_heating
    unit = Q(1 // 8192)
    et = (3 // 2, 11 // 4, 11 // 4, 11 // 4)[k] * unit
    it = (1 // 2, 2, 11 // 4, 11 // 4)[k] * unit
    @test e.cumulative_launch_energy == et
    @test i.cumulative_debit == it
    @test e.cumulative_work +
          e.cumulative_unabsorbed_residual +
          e.cumulative_outside_absorbed_energy == et
    @test i.cumulative_other_species_absorption +
          i.cumulative_unallocated_launch +
          sum(r -> sum(r.cumulative_absorption), i.receivers) == it
    for (j, r) in pairs(i.receivers)
        @test r.cumulative_work.ideal + r.total_pending == r.cumulative_absorption.mapped
        @test r.cumulative_work.stored ==
              r.cumulative_work.ideal + r.cumulative_work.storage_residual
        @test r.cumulative_absorption.mapped > 0
        p = pops[r.population]
        old = st.ion_rf_phase.receivers[j].before
        old === nothing && continue
        masses = Q(p.m) .* Q.(p.weight)
        V = map(x -> Q.(x), p.v)
        V0 = map(x -> Q.(x), old)
        dp = map((a, b) -> dot(masses, a .- b), V, V0)
        dK = sum(map((a, b) -> dot(masses, a .^ 2 .- b .^ 2), V, V0)) / 2
        @test dp == r.last_work.cartesian_momentum_residual
        @test dK == r.last_work.stored
    end
    @test e.cumulative_work > 0
    @test isempty(i.opening_density_and_temperatures) == (k >= 4)
    @test isempty(e.opening_density_and_temperature) == (k >= 3)
end
function coupled(which)
    root = joinpath(@__DIR__, "coupled")
    mkpath(root)
    for (T, policy) in ((Float32, :resolved), (Float64, :midpoint))
        base = joinpath(root, "$(T)_$(policy)")
        h = T(1 / 1024)
        file(x) = string(base, ".", x)
        if which == :write
            run = build(T, policy)
            for k = 1:4
                cost = @timed step!(run..., h)
                audit(run...)
                if k == 1
                    save_checkpoint(file("raw"), run...)
                    archive_run(file("arc"), run...)
                end
                serialize(file(k), H._checkpoint_state(run...))
                @show which T policy k cost.time cost.bytes
                flush(stdout)
            end
        else
            for (load, ext) in ((load_checkpoint!, "raw"), (load_archive!, "arc"))
                run = build(T, policy)
                cost = @timed load(run..., file(ext))
                @show which T policy ext cost.time cost.bytes
                for k = 1:4
                    k > 1 && step!(run..., h)
                    audit(run...)
                    @test same(H._checkpoint_state(run...), deserialize(file(k)))
                end
                flush(stdout)
            end
        end
        GC.gc()
    end
    @show Sys.maxrss() Sys.free_memory()
end
@testset "Mixed launch, unequal charges, partial depletion, raw and archive replay" begin
    coupled("read" in ARGS ? :read : :write)
end
