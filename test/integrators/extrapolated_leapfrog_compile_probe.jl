# Temporary: measure the first step of each closure before and after the particle kernels of the
# hybrid step receive their arrays instead of the whole stepper.
using HybridPlasmaPIC, Test
const H = HybridPlasmaPIC

function plasma(build, closure)
    g = FourierGrid((4,), (2pi,))
    ions = ParticleSet{1,Float64}(4; m = 4.0)
    load_lattice!(ions, (0.0,), g.L, g.n)
    set_density_weight!(ions, 1, g)
    ions.v[1] .= [0.1, -0.2, 0.3, 0.05]
    ions.v[2] .= [0.2, 0.1, -0.1, 0.0]
    st = build(g, HybridModel(closure), CIC(), 4)
    fill!(st.fields.pe, 1)
    fill!(st.fields.B[1], 1)
    st.fields.B[2] .= [0.1, 0.0, -0.1, 0.0]
    build === CAMCLStepper ? init_camcl!(st, ions) : init!(st, ions)
    return st, ions
end

advance!(st, ions) = step!(st, ions, 0.01)
advance!(st::CAMCLStepper, ions) = step_camcl!(st, ions, 0.01)
allocated(st, ions) = @allocated advance!(st, ions)

function measure(label, build, closure)
    st, ions = plasma(build, closure)
    seconds = @elapsed advance!(st, ions)
    allocated(st, ions)
    bytes = allocated(st, ions)
    name = string(nameof(build), " ", nameof(typeof(closure)))
    println("[probe] ", rpad(label, 8), rpad(name, 52), round(seconds; digits = 2), " s ", bytes)
    state = map(copy, (ions.x..., ions.v..., st.fields.B..., st.fields.E..., st.fields.pe))
    return state, bytes
end

const OLD = (
    (HybridStepper, EvolvingElectrons(5 / 3)),
    (HybridStepper, TransportElectrons(5 / 3)),
    (HybridStepper, IsothermalElectrons(0.1)),
    (CAMCLStepper, IsothermalElectrons(0.1)),
)
const NEW = (
    (HybridStepper, ConductingElectrons(5 / 3; κ = 0.1)),
    (HybridStepper, FaceFluxLimitedConductingElectrons(5 / 3; kappa = 0.1, electron_mass = 0.25)),
    (HybridStepper, PolytropicElectrons(0.1, 1.0, 5 / 3)),
    (CAMCLStepper, PolytropicElectrons(0.1, 1.0, 5 / 3)),
)

const BEFORE = [measure("before", case...) for case in OLD]

Core.eval(
    H,
    quote
        function _push_hybrid_midpoint_raw_moments!(
            st,
            ps::ParticleSet{D,T},
            dtT::T,
            kick_dt::T,
        ) where {D,T}
            ws = (Ep = st.Ep, Bp = st.Bp, xmid = st.xmid)
            midpoint = _push_hybrid_population!(st, ws, ps, dtT, kick_dt)
            _deposit_density_momentum_moments!(st.fn, st.fui, midpoint, st.g, st.shape, st.work)
            return st
        end
    end,
)

const AFTER = [measure("after", case...) for case in OLD]
foreach(case -> measure("new type", case...), NEW)

@testset "Results and allocations stay the same" begin
    for ((state, bytes), (new_state, new_bytes)) in zip(BEFORE, AFTER)
        @test new_state == state
        @test new_bytes <= bytes
    end
end
