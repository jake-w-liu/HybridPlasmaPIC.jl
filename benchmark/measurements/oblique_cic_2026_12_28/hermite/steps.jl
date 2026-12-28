using HybridPlasmaPIC
include(joinpath(pkgdir(HybridPlasmaPIC), "benchmark", "open_hall_enthalpy_gather.jl"))

isempty(ARGS) || hgcatalog(ARGS...)

function pair(config, seed)
    st, old = _oblique_shock_model(config, seed; pressure_force = :enthalpy_gradient)
    species = deepcopy(old)
    op = MixedShockOperators(st.op.n, st.op.L)
    controls = st.controls
    test = OpenHallHybrid(
        op,
        st.model,
        species,
        st.sources;
        pressure_force = :enthalpy_gradient,
        pressure_gather = :hermite,
        rng = copy(st.rng),
        ion_boundary = st.ion_boundary,
        targets = st.targets,
        sat_speeds = st.sat_speeds,
        B = st.fields.B,
        normal_field = st._configuration.normal_field,
        field_rtol = controls.field_rtol,
        max_levels = controls.max_levels,
        max_births = controls.max_births,
        max_particles = controls.max_particles,
        max_draws = controls.max_draws,
    )
    init!(test, species)
    @test isequal(
        merge(st._configuration, (; gather = :cic_with_bicubic_enthalpy_gradient_v1)),
        test._configuration,
    )
    @test st.fields.n == test.fields.n
    @test st.fields.E == test.fields.E
    @test st.fields.B == test.fields.B
    @test bytes2hex(sha256(reinterpret(UInt8, vec(st.fields.n)))) == only(
        split(row, '\t')[10] for row in readlines(joinpath(tables, "gather.tsv")) if
        startswith(row, "$(config.cell)\t$(config.protons)\t$seed\tenthalpy_gradient\t")
    )
    return st, old, test, species
end

function sample(io, config)
    st, old, test, species = pair(config, 1)
    for it = 1:2
        for (name, model, ps) in (("enthalpy", st, old), ("hermite", test, species))
            step!(model, ps, 1 / config.steps)
            r = model.last_report
            defect = Float64(r.kick_energy - r.kick_work)
            @test abs(defect) < 1e-8
            ratio = Float64(r.error / r.tolerance)
            @test ratio <= 1
            hglineout(
                io,
                config.cell,
                config.protons,
                name,
                it,
                r.rhs_evaluations,
                r.level,
                r.births,
                r.exits,
                ratio,
                Float64(r.kick_momentum[2]),
                Float64(r.kick_work),
                defect,
                Float64.(r.energy_residual)...,
            )
        end
        if it == 1
            @test st.fields.B == test.fields.B
            @test st.fields.n != test.fields.n
            @test st.last_report.births == test.last_report.births
        end
    end
    flush(io)
end

@testset "Two physical oblique steps per paired opening load" begin
    @test VERSION == v"1.13.5"
    @test BLAS.get_num_threads() == Threads.nthreads() == 1
    open(joinpath(ARGS[2], "steps.tsv"), "w") do io
        hglineout(
            io,
            "d",
            "p",
            "policy",
            "it",
            "rhs",
            "level",
            "births",
            "exits",
            "error_over_tolerance",
            "momentum_y",
            "kick_work",
            "kick_defect",
            "energy_res_lo",
            "energy_res_hi",
        )
        for cfg in (_OBLIQUE_BASE, (; _OBLIQUE_BASE..., cell = 0.25, protons = 20, helium = 5))
            sample(io, cfg)
            GC.gc(true)
        end
    end
end
