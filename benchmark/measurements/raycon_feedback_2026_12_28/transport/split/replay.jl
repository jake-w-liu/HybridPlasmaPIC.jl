using HybridPlasmaPIC, Test, LinearAlgebra, Serialization
const H = HybridPlasmaPIC
const R = H.Raycon
include_string(
    @__MODULE__,
    "function agrees(" * split(
        split(read("benchmark/raycon_history.jl", String), "function agrees(")[2],
        "function advance!(",
    )[1],
)
const h = 1 / 16384
function prep()
    record = H._tah_rf_ray_record(R.cmod_parameters())
    problem = H._tah_rf_ray_problem((; record..., freq = 62e6, kphi = 0.0))
    problem.t0[1] = 10.0
    units = PlasmaUnits(1e20, 1.0, problem.cnst.mp, problem.cnst.e, 4e-7 * pi, problem.cnst.c)
    di = inertial_length(units)
    mesh = ToroidalAnnulusGrid(
        (3, 5, 3);
        R0 = 0.67 / di,
        r_inner = 0.005 / di,
        r_outer = 0.18 / di,
        T = Float64,
    )
    kw = (
        s = 0.4898389602455894,
        m = 0.5,
        theta = 0.0,
        kr = -31.5di,
        kz = 0.0,
        W0 = zeros(2, 2),
        sigma_span = 0.0001,
        max_conversions = 1,
    )
    t = R.trace_rays(units, problem; kw..., amplitude = true)
    ev = only(t.conversions)
    w = first(t.amplitude)
    k = findfirst(j -> w.sigma[j] == ev.sigma && w.lnP[j] < -1e-8, eachindex(w.sigma))
    println((;
        split = ev.sigma,
        sigma = w.sigma[k-1:k],
        flags = w.inkspace[k-1:k],
        loss = sum(a -> a.dep[1, end], t.amplitude),
    ))
    feedback = (
        flux_surfaces = (0.25,),
        blend_span = (0.15, 0.30),
        poloidal_samples = 64,
        deposition_scale = 1e75,
    )
    rf_heating = raycon_annulus_heating(
        mesh,
        units,
        problem;
        kw...,
        electron_species = 1,
        electron_power = 12.0,
        deposition = :resolved,
        feedback,
    )
    p = ParticleSet{3,Float64}(240; q = 1, m = 2)
    load_toroidal_annulus_cold!(p, mesh; number_density = 1.0, particles_per_cell = (2, 2, 2))
    beta0 = toroidal_annulus_vacuum_flux(mesh; strength = 1.0)
    st = ToroidalAnnulusHybridPIC(
        mesh,
        [p];
        beta0,
        pe0 = fill(0.25, mesh.n),
        pressure_reservoir = (0.25, 0.25),
        rf_heating,
    )
    return init!(st, [p])
end
function challenge(mode)
    raw = joinpath(ENV["RAYCON_STUDY"], "split.raw")
    arc = joinpath(ENV["RAYCON_STUDY"], "split.arc")
    @show pathof(H) mode
    st = prep()
    if mode == "write"
        step!(st, st.owners, h)
        d = toroidal_annulus_diagnostics(st)
        @test d.accounting_defect == 0 && d.rf_heating.cumulative_work > 0
        println((; power = Float64(st.rf_feedback.power[1]), peak = Sys.maxrss()))
        flush(stdout)
        @time save_checkpoint(raw, st)
        @time archive_run(arc, st)
    else
        old = deserialize(raw)
        pre = old.rf_feedback
        run() = H._tah_rf_trace_feedback(st.mesh, st.rf_heating, pre.samples)
        maps = run()
        println((;
            changed = sum(pre.density .!= maps[1]),
            power_in_mesh = Float64(maps[2][1]),
            maxerror = Float64(maximum(abs.(pre.density - maps[1]))),
        ))
        @test pre.density != maps[1]
        @test pre.power == maps[2]
        @test Base.ScopedValues.with(run, R._legacy_split_replay => true) ==
              (pre.density, pre.power)
        @test H._tah_rf_replay_map(run, (pre.density, pre.power), "map mismatch", :resolved) ==
              pre.density
        @test !R._legacy_split_replay[]
        for (loader!, file) in ((load_checkpoint!, raw), (load_archive!, arc))
            @time loader!(st, file)
            @test agrees(H._checkpoint_state(st), old)
            @test st.rf_feedback.density == pre.density
            step!(st, st.owners, h)
            d = toroidal_annulus_diagnostics(st)
            @test d.accounting_defect == 0 && d.rf_heating.cumulative_work > 0
            @test st.rf_feedback.density == maps[1]
            @test !R._legacy_split_replay[]
            @show file Float64(d.rf_heating.cumulative_work) Sys.maxrss()
        end
    end
end
@testset "A185 historical resolved split" begin
    challenge(ARGS[1])
end
