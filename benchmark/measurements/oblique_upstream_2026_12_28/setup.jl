using LinearAlgebra, Test, SHA
include(joinpath(pwd(), "validation", "42_preisser2020_oblique_shock", "shock.jl"))

const LENGTH = 24.0
const WIDTH = 4.0
const STOP = 600
const SKIP = 25
const DT = 0.01
const CASES = ((0.5, 64, 16), (0.25, 20, 5))
const PARAMS = ((true, 0.0), (true, 0.01), (false, 0.0))
const B0 = (cosd(_OBLIQUE_SHOCK.angle), sind(_OBLIQUE_SHOCK.angle), 0.0)
const ROOT = abspath(ARGS[1])

function initial(cell, protons, helium, seed, reflect, diffusivity)
    (; drift, electron_pressure, proton_spread, helium_spread) = _OBLIQUE_SHOCK
    f = _OBLIQUE_BASE.fraction
    L = (LENGTH, WIDTH)
    cells = Int.(L ./ cell)
    op = MixedShockOperators((cells[1] + 1, cells[2]), L)
    load = ((1 - f, protons, proton_spread), (f, helium, helium_spread))
    rng = Xoshiro(seed)
    ions = map(1:2) do k
        density, markers, spread = load[k]
        p = ParticleSet{2,Float64}(prod(cells) * markers; q = Float64(k), m = Float64(k^2))
        for i in eachindex(p.weight)
            p.x[1][i] = L[1] * rand(rng)
            p.x[2][i] = L[2] * rand(rng)
            p.v[1][i] = -drift + spread * randn(rng)
            p.v[2][i], p.v[3][i] = spread * randn(rng), spread * randn(rng)
        end
        p.weight .= density * cell^2 / markers
        p.id .= global_particle_id.(eachindex(p.id); species = k - 1)
        p
    end
    closed = OpenHallReservoir(1.0, -1.0, 0.0)
    sources = map(collect(load)) do (density, markers, spread)
        weight = density * cell^2 / markers
        (
            closed,
            OpenHallReservoir(density, drift, spread; tangent_spread = (spread, spread), weight),
        )
    end
    most = ceil(Int, 1.5 * drift * STOP * DT * WIDTH / cell^2 * (protons + helium))
    law = PolytropicElectrons(electron_pressure, 1.0, 5 / 3)
    st = OpenHallHybrid(
        op,
        HybridModel(law; η = diffusivity),
        ions,
        sources;
        pressure_force = :enthalpy_gradient,
        rng = Xoshiro(seed + 1000),
        ion_boundary = reflect ? (:specular, :absorbing) : (:absorbing, :absorbing),
        targets = (B0[2:3], B0[2:3]),
        sat_speeds = reflect ? nothing : (drift, drift),
        normal_field = B0[1],
        B = map(b -> fill(b, op.n), B0),
        field_rtol = 1e-6,
        max_levels = 12,
        max_births = most,
        max_particles = prod(cells) * (protons + helium) + most,
        max_draws = 100most,
    )
    return init!(st, ions), ions
end

function emit(io, st, ions, step)
    f = st.fields
    for a in (f.B..., f.n)
        @test all(isfinite, a)
        write(io, a)
    end
    h = _oblique_shock_profile(step * DT, st, ions)
    @test h.protons .+ 2 * h.helium ≈ vec(sum(f.n; dims = 2)) ./ size(f.n, 2) rtol = 1e-12
    for a in (h.B, h.protons, h.helium)
        write(io, a)
    end
    if step > 0
        r = st.last_report
        @test r.step == step && r.error <= r.tolerance
        @test abs(Float64(r.physical_charge_after - r.grid_charge_after)) < 1e-10
    end
end
