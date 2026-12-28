# Initial field source on the exact case-42 and case-46 particle loads.
# Cross both meshes with both particles-per-cell settings. Take no time step.
using LinearAlgebra, Test
const REPO = isempty(ARGS) ? pwd() : abspath(only(ARGS))
include(joinpath(REPO, "validation", "42_preisser2020_oblique_shock", "shock.jl"))
const HP = HybridPlasmaPIC

avg(v) = sum(v) / length(v)
rms(v) = sqrt(sum(abs2, v) / length(v))
# Exclude four axial rows at each end to separate the bulk from the traces.
interior(a) = @view a[5:end-4, :]
norm3(a) = sqrt(sum(v -> rms(interior(v))^2, a))

function source(setting, seed)
    st, ions = _oblique_shock_model(setting, seed)
    op = st.op
    (; n, B, ui) = st.fields
    buffers() = ntuple(_ -> zero(n), 3)
    actual, cold, static, projected = ntuple(_ -> buffers(), 4)
    zero_velocity = buffers()
    w = st.work.hall
    # The moment density is ion charge density. The saved profiles are number
    # densities, so include the factor of two for He++ before comparing rows.
    cut = _oblique_shock_profile(0.0, st, ions)
    transverse_mean = vec(sum(n; dims = 2)) ./ size(n, 2)
    @test transverse_mean ≈ cut.protons .+ 2 .* cut.helium rtol = 1e-12
    @test dot(op.sbp.H, transverse_mean) / op.L[1] ≈ 1 + setting.fraction
    @test st.model.closure == PolytropicElectrons(0.25, 1.0, 5 / 3)
    @test all(v -> all(==(first(v)), v), B)
    # Subtract identical flows with and without pressure. Repeat on the
    # stationary plasma to isolate the pressure term without cancellation.
    no_pressure = HybridModel(PolytropicElectrons(0.0, 1.0, 5 / 3))
    mixed_hall_rhs!(actual, B, n, ui, st.model, op, w)
    mixed_hall_rhs!(cold, B, n, ui, no_pressure, op, w)
    mixed_hall_rhs!(static, B, n, zero_velocity, st.model, op, w)
    @test all(iszero, static[1]) && all(iszero, static[2])
    @test norm3(map(-, map(-, actual, cold), static)) < 1e-12
    # Apply the production wall, target, SAT and projection to the same input.
    HP._open_hall_rate!(st, projected, B, n, zero_velocity, nothing, nothing, nothing, nothing)
    @test norm3(map(-, static, projected)) < 1e-12
    # dH/dn = p'(n)/n. The integration constant is arbitrary.
    H = @. (5 / 8) * (n^(2 / 3) - 1.0)
    g, control = buffers(), buffers()
    mixed_gradient!((g[1], g[2]), H, op)
    mixed_curl!(control, g, op)
    @test norm3(control) < 1e-12
    return (;
        density_rms = rms(interior(n) .- (1 + setting.fraction)),
        total = norm3(actual),
        pressure = norm3(static),
        projected = norm3(projected),
        control = norm3(control),
        bytes = Base.summarysize((st, ions)),
    )
end

@testset "Two meshes and two marker populations" begin
    @test VERSION >= v"1.13"
    @test Threads.nthreads() == BLAS.get_num_threads() == 1
    for cell in (0.5, 0.25), (protons, helium) in ((64, 16), (20, 5))
        setting = (; _OBLIQUE_BASE..., cell, protons, helium)
        samples = map(1:4) do seed
            result = source(setting, seed)
            GC.gc(true)
            result
        end
        values(k) = [s[k] for s in samples]
        println((;
            cell,
            protons,
            helium,
            density_rms = avg(values(:density_rms)),
            pressure = avg(values(:pressure)),
            pressure_range = extrema(values(:pressure)),
            projected = avg(values(:projected)),
            fraction = avg(values(:pressure) ./ values(:total)),
            control_max = maximum(values(:control)),
            state_bytes = maximum(values(:bytes)),
        ))
        flush(stdout)
    end
end
