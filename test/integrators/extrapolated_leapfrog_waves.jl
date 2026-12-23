# The coupled magnetic field and electron pressures in the substeps of the explicit hybrid model.
using HybridPlasmaPIC, Test, Main.TestSupport
include("../models/support/implicit_hybrid.jl")

const EVOLVING = EvolvingElectrons(5 / 3)

# The ions of the implicit tests are now so heavy that their velocities never change.
function heavy(closure; options...)
    source, ions = plasma(closure === GYROTROPIC ? GYROTROPIC : EVOLVING; ready = false)
    foreach(p -> p.m = 2.0^60, ions)
    model = haskey(options, :resistivity) ? CoulombHybridModel : HybridModel
    st = HybridStepper(source.g, model(closure; options...), CIC(), 0)
    foreach(copyto!, (st.fields.B..., st.fields.pe), (source.fields.B..., source.fields.pe))
    closure === GYROTROPIC && copyto!(st.fields.cgl_dp, source.fields.cgl_dp)
    return init!(st, ions), ions
end

# The density and the flux of all ions and of each species after they have flown for the time h.
function moments(ions, h)
    parts = map(ions) do p
        v = stack(p.v)
        G, charge = clouds(CIC(), stack(p.x) + h * v[:, 1:2]), p.q / VOLUME * p.weight
        (p.q, G * charge, G * (charge .* v))
    end
    return sum(r for (_, r, _) in parts), sum(F for (_, _, F) in parts), parts
end

const LOSSES = (; η = 1 / 16, ηH = 1 / 1024)
const COULOMB = (; resistivity = 1 / 16, viscosity = 1 / 512, ηH = 1 / 1024)
const CLOSURES = (
    evolving = (EVOLVING, (;)),
    transport = (TransportElectrons(5 / 3), LOSSES),
    coulomb = (TransportElectrons(5 / 3), COULOMB),
    coulomb_aligned = (aligned(1 / 8, 1 / 32), (; COULOMB..., ηH = 0)),
    aligned = (aligned(1 / 8, 1 / 32), LOSSES),
    limited = (CONDUCTING, LOSSES),
    gyrotropic = (GYROTROPIC, (;)),
)

@testset "The substeps solve the field equations, $name" for name in keys(CLOSURES)
    closure, losses = CLOSURES[name]
    st, ions = heavy(closure; losses...)
    f, gyrotropic = st.fields, name === :gyrotropic
    # The columns of the state are the magnetic field and the pressures.
    state() = stack(vec, gyrotropic ? (f.B..., f.pe, f.cgl_dp) : (f.B..., f.pe))
    heat(y) = VOLUME * sum(y[:, 4:end] * [1, 1 / 2])
    y = state()
    initial = gyrotropic ? heat(y) : 0
    for (h, NB) in ((1 / 1024, 2), (1 / 2048, 1))
        old, tau = y, h / NB
        n, M, parts = moments(ions, h / 2)
        function rate(y)
            e = electrons(st.model, n, M, y[:, 1:3], y[:, 4:end]; parts)
            return hcat(-curl(e.field), e.rate)
        end
        for _ = 1:NB
            first = rate(y)
            second = rate(y + tau / 2 * first)
            third = rate(y + tau / 2 * second)
            y += tau / 6 * (first + 2second + 2third + rate(y + tau * third))
        end
        n, M, parts = moments(ions, h)
        step!(st, ions, h; NB)
        @test near(state(), y, 256eps())
        @test maximum(abs, y - old) > 1e-3
        field = electrons(st.model, n, M, y[:, 1:3], y[:, 4:end]; parts).field
        @test near(stack(vec, f.E), field, 4096eps())

        # The electrons gain the same work by strain, by stress and by the force of the pressure.
        gyrotropic || continue
        report = gyrotropic_electron_diagnostics(st)
        (; history) = report
        @test near(report.internal_energy, heat(y), 64eps())
        @test near(history.initial_energy, initial, 64eps())
        @test near(report.last_stress_rounding_defect, 0, 64eps())
        @test near(report.last_force_duality_defect, 0, 64eps())
        @test near(report.last_pressure_spatial_defect, 0, 64eps())
        # An exact sum of the strain work would need the squares of B in all cells as divisors.
        @test ndigits(denominator(history.cumulative.strain_work); base = 2) < 1000
        for (ledger, before) in ((history.last, heat(old)), (history.cumulative, initial))
            works = [getfield(ledger, name) for name in fieldnames(typeof(ledger))]
            @test near(works, (heat(y) - before) .* [1, 1, 1, 1, 1, 0], 64eps())
        end
    end
end

@testset "Only gyrotropic electrons have two pressures" begin
    st, _ = heavy(EVOLVING)
    @test_throws "requires EvolvingCGLElectrons" gyrotropic_electron_pressures(st)
end
