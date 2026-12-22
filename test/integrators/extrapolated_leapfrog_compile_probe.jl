# Temporary: measure which methods of the hybrid step are compiled again for each closure.
using HybridPlasmaPIC, Test
const H = HybridPlasmaPIC

function plasma(closure; options...)
    g = FourierGrid((4,), (2pi,))
    ions = ParticleSet{1,Float64}(4; m = 2.0^60)
    load_lattice!(ions, (0.0,), g.L, g.n)
    set_density_weight!(ions, 1, g)
    st = HybridStepper(g, HybridModel(closure; options...), CIC(), 4)
    fill!(st.fields.pe, 1)
    fill!(st.fields.B[1], 1)
    return st, ions
end

report(name, seconds) = println("[probe] ", rpad(name, 36), round(seconds; digits = 3))
compiled(f, args...) = report(nameof(f), @elapsed precompile(f, typeof.(args)))

@testset "Compilation of the hybrid step" begin
    st, ions = plasma(EvolvingElectrons(5 / 3))
    report("first closure", @elapsed step!(init!(st, ions), ions, 0.01))
    for closure in (
        TransportElectrons(5 / 3),
        ConductingElectrons(5 / 3; κ = 0.1),
        FaceFluxLimitedConductingElectrons(5 / 3; kappa = 0.1, electron_mass = 0.25),
        IsothermalElectrons(0.1),
    )
        st, ions = plasma(closure)
        println("[probe] === ", nameof(typeof(closure)))
        factor = H._validated_boris_factor(ions)
        qm, h = H._boris_native_factor(factor), 0.01
        compiled(H._hybrid_kick_drift!, ions, st, factor, h, h, Val(false))
        compiled(H._hybrid_kick_drift!, ions, st, factor, h, h, Val(true))
        compiled(H._push_hybrid_gathered!, ions, st, factor, qm, h, h, h, true, st.g.L)
        compiled(H._push_hybrid_population!, st, st, ions, h, h)
        compiled(H._push_hybrid_midpoint_moments!, st, ions, h, h)
        if closure isa IsothermalElectrons
            compiled(H._rk4_B!, st, h)
        else
            work = st.pressure_work
            f = st.fields
            compiled(H._bpressure_rhs!, st.k1, work.kp[1], f.B, f.pe, st, 1, 1, h)
            compiled(H._rk4_Bp!, st, h, 1)
        end
        compiled(H._advance_hybrid_fields!, st, h, 1)
        compiled(H._hybrid_integer_moments!, st, ions)
        compiled(H._carried_ohms_law!, st)
        compiled(H._hybrid_predictor_raw_moments!, st, ions, h)
        compiled(H._recenter_carried_E!, st, ions, h)
        compiled(H._validate_pressure_step_state, st, ions)
        compiled(H._save_pressure_transaction!, st, ions)
        compiled(H._restore_pressure_transaction!, st, ions)
        compiled(H._step_hybrid!, st, ions, h, 1, nothing)
        compiled(init!, st, ions)
        report("init! still compiles", @elapsed init!(st, ions))
        report("step! still compiles", @elapsed step!(st, ions, h))
    end
    @test true
end
