module TestSlabGyrokineticGuides
using HybridPlasmaPIC, FFTW, Test
const H = HybridPlasmaPIC

# One marker sits on each node. The first ion's weights vary by 1/16 in x and z and sum
# to the electron number exactly, so kinetic runs are neutral. The second ion's charge
# varies with the same sign, so the field stays nonzero.
const CELLS = (4, 4, 6)
function loaded(; kinetic = false, second = false, settings...)
    grid = FourierGrid(CELLS, Float64.(CELLS))
    function population(q, m, modulation)
        p = GyrocentreSet{Float64}(prod(CELLS); q, m)
        for (i, I) in enumerate(CartesianIndices(CELLS))
            foreach(d -> p.X[d][i] = I[d] - 1, 1:3)
            p.weight[i] = 1 + modulation * ((I[1] <= 2) == (I[3] <= 3) ? 1 : -1)
            p.vpar[i] = isodd(i) ? 1 / 8 : -1 / 4
            p.mu[i] = 1 / 64
        end
        return p
    end
    species = [population(1.0, 1.0, 1 / 16)]
    second && push!(species, population(2.0, 4.0, 1 / 32))
    kinetic && push!(species, population(-1.0, 1 / 16, 0.0))
    electrons = kinetic ? (permittivity = 1 / 2,) : (Te = 1.0,)
    st = SlabGyrokineticPIC(
        grid,
        species;
        B0 = 1.0,
        nring = 4,
        field_rtol = 1e-11,
        electrons...,
        settings...,
    )
    init!(st, species)
    return st, species
end

# Guide direction components u and w of the documented harmonics, for B0 = 1.
function guide(
    x,
    z,
    L;
    mirror_amplitude = 0.0,
    mirror_y_amplitude = 0.0,
    mirror_modes = (1, 1),
    mirror_phase_turns = (0, 0),
    mirror_x_shear = nothing,
    ignored...,
)
    angle(k) = 2 * (mirror_modes[k] * z / L[3] + mirror_phase_turns[k])
    shear =
        mirror_x_shear === nothing ? 1.0 :
        sinpi(2 * (mirror_x_shear.mode * x / L[1] + mirror_x_shear.phase_turns))
    return mirror_amplitude * sinpi(angle(1)), mirror_y_amplitude * cospi(angle(2)) * shear
end

const PLANAR = (; mirror_amplitude = 0.4)
const VECTOR = (; mirror_amplitude = 0.4, mirror_y_amplitude = 0.25)
const HARMONIC = (; VECTOR..., mirror_modes = (2, 1), mirror_phase_turns = (1 // 8, 0))
const SHEARED = (; HARMONIC..., mirror_x_shear = (mode = 1, phase_turns = 1 // 8))
const LOCAL = (; polarization = :local_perpendicular)
const FLR = (; polarization = :maxwellian_flr, polarization_temperatures = (0.4, 1.5))

# Apply (D₊ᵀ A D₊ + D₋ᵀ A D₋)/2 with A = chi/W² (I - b bᵀ) at each node, plus the
# adiabatic response or the vacuum Laplacian, directly from their definitions.
function local_operator(phi, st, species, settings; kinetic)
    grid, n = st.g, CELLS
    chi = sum(p -> p.m * sum(p.weight), species) / prod(grid.L)
    shift(I, d, s) = CartesianIndex(ntuple(a -> a == d ? mod1(I[a] + s, n[a]) : I[a], 3))
    function tensor(I)
        u, w = guide((I[1] - 1) * grid.dx[1], (I[3] - 1) * grid.dx[3], grid.L; settings...)
        W2 = 1 + u^2 + w^2
        b = (u, w, 1.0)
        return [chi / W2 * ((r == c) - b[r] * b[c] / W2) for r = 1:3, c = 1:3]
    end
    out = zero(phi)
    for s in (1, -1)
        flux = map(CartesianIndices(phi)) do I
            tensor(I) * [s * (phi[shift(I, d, s)] - phi[I]) / grid.dx[d] for d = 1:3]
        end
        for I in CartesianIndices(phi), d = 1:3
            out[I] += s * (flux[shift(I, d, -s)][d] - flux[I][d]) / (2 * grid.dx[d])
        end
    end
    if kinetic
        for I in CartesianIndices(phi), d = 1:3
            out[I] += (2 * phi[I] - phi[shift(I, d, 1)] - phi[shift(I, d, -1)]) / (2 * grid.dx[d]^2)
        end
    else
        density = sum(p -> p.q * sum(p.weight), species) / prod(grid.L)
        out .+= density .* (phi .- sum(phi; dims = (2, 3)) ./ (n[2] * n[3]))
    end
    return out
end

@testset "Local polarization solves the tensor field equation" begin
    for (kinetic, settings) in
        ((false, (;)), (false, PLANAR), (false, HARMONIC), (true, VECTOR), (true, SHEARED))
        st, species = loaded(; kinetic, settings..., LOCAL...)
        foreach(_ -> step!(st, species, 1 / 32), 1:2)
        source = st.rho_gc .- sum(st.rho_gc) / length(st.rho_gc)
        applied = local_operator(st.phi, st, species, settings; kinetic)
        scale = maximum(abs, source)
        @test scale > 1 / 100 && maximum(abs, st.phi) > 1 / 1000
        @test maximum(abs, applied .- source) <= 1e-9 * scale
        @test abs(sum(st.phi)) <= 1e-9 * length(st.phi) * maximum(abs, st.phi)
    end
end

# Γ₀(b) is the mean of exp(-b (1 - cos θ)). The periodic sum converges spectrally.
gamma0(b) = sum(j -> exp(-b * (1 - cospi(j / 128))), 0:255) / 256

@testset "Fourier polarization with Maxwellian Larmor radii or kinetic electrons" begin
    for kinetic in (false, true)
        st, species = kinetic ? loaded(; kinetic) : loaded(; second = true, FLR...)
        foreach(_ -> step!(st, species, 1 / 32), 1:2)
        grid, volume = st.g, prod(st.g.L)
        rho, phi = fft(st.rho_gc) ./ length(st.rho_gc), fft(st.phi) ./ length(st.phi)
        density(p) = sum(p.weight) / volume
        function symbols(I)
            k = ntuple(d -> grid.kfull[d][I[d]], 3)
            perpendicular = k[1]^2 + k[2]^2
            if kinetic
                polarization = sum(p -> p.m * density(p), species) * perpendicular
                return polarization, sum(abs2, k) / 2
            end
            polarization = sum(zip(species, FLR.polarization_temperatures)) do (p, T)
                p.q^2 * density(p) / T * (1 - gamma0(perpendicular * p.m * T / p.q^2))
            end
            adiabatic = I[2] == 1 && I[3] == 1 ? 0.0 : sum(p -> p.q * density(p), species)
            return polarization, adiabatic
        end
        rows = filter(I -> Tuple(I) != (1, 1, 1), vec(collect(CartesianIndices(CELLS))))
        scale = maximum(I -> abs(rho[I]), rows)
        @test scale > 1 / 1000
        @test all(I -> abs(sum(symbols(I)) * phi[I] - rho[I]) <= 1e-9 * scale, rows)
        stored(part) = volume * sum(I -> symbols(I)[part] * abs2(phi[I]), rows) / 2
        energy = slab_gyrokinetic_diagnostics(st, species).energy
        @test energy.polarization ≈ stored(1) rtol = 1e-9
        response = kinetic ? energy.vacuum_electric : energy.electron_response_free_energy
        @test response ≈ stored(2) rtol = 1e-9
    end
end

# A huge vacuum permittivity removes the self-field, and a resting electron at the
# same place keeps the charge neutral. The ion then moves in the guide alone.
function free_ion(X, vpar, mu; settings...)
    grid = FourierGrid((4, 4, 8), (4.0, 4.0, 8.0))
    ion = GyrocentreSet{Float64}(1; q = 1.0, m = 2.0)
    electron = GyrocentreSet{Float64}(1; q = -1.0, m = 1.0)
    for p in (ion, electron)
        foreach(d -> p.X[d][1] = X[d], 1:3)
        p.weight[1] = 1.0
    end
    ion.vpar[1], ion.mu[1] = vpar, mu
    species = [ion, electron]
    st = SlabGyrokineticPIC(grid, species; B0 = 1.0, permittivity = 2.0^60, nring = 4, settings...)
    init!(st, species)
    return st, species
end
wrapped(x, L) = rem(x, L, RoundNearest)

@testset "Mirror bounce and transit times" begin
    a, L, mu, m = 1 / 2, 8.0, 1 / 4, 2.0
    W(z) = sqrt(1 + (a * sinpi(2z / L))^2)
    # The ion turns at z = 1. With z = sin(t) the quarter period has a smooth integrand.
    function slowness(turn)
        z = sinpi(turn)
        return W(z) * cospi(turn) / sqrt(2 * mu * (W(1.0) - W(z)) / m)
    end
    quarter = π / 128 * sum(j -> slowness((j - 1 / 2) / 128), 1:64)
    central = -sqrt(2 * mu * (W(1.0) - 1) / m)
    # The guiding centre follows the field line, dx/dz = a sin(2π z/L).
    shift = -a * L / 2π * (1 - cospi(2 / L))
    errors = map((64, 128)) do steps
        st, species = free_ion((2.0, 2.0, 1.0), 0.0, mu; mirror_amplitude = a)
        ion = species[1]
        foreach(_ -> step!(st, species, 4 * quarter / steps), 1:steps÷4)
        centre = (wrapped(ion.X[3][1], L), ion.vpar[1] - central, ion.X[1][1] - 2 - shift)
        foreach(_ -> step!(st, species, 4 * quarter / steps), 1:3steps÷4)
        return abs.((centre..., ion.X[3][1] - 1, ion.vpar[1], ion.X[1][1] - 2))
    end
    @test all(errors[1] .<= (3e-6, 3e-8, 3e-6, 3e-6, 1e-6, 3e-6))
    @test errors[2][1] <= errors[1][1] / 12 && errors[2][4] <= errors[1][4] / 12

    # A faster ion passes the field maximum and crosses the box in its transit time.
    energy = m / 2 + mu
    transit = sum(j -> W(L * j / 64) / sqrt(2 * (energy - mu * W(L * j / 64)) / m), 1:64) * L / 64
    st, species = free_ion((2.0, 2.0, 0.0), 1.0, mu; mirror_amplitude = a)
    slowest = Inf
    for _ = 1:64
        step!(st, species, transit / 64)
        slowest = min(slowest, species[1].vpar[1])
    end
    @test abs(wrapped(species[1].X[3][1], L)) <= 2e-7 && abs(species[1].vpar[1] - 1) <= 1e-9
    @test slowest ≈ sqrt(2 * (energy - mu * W(2.0)) / m) atol = 1e-6
end

@testset "Marker energy converges at fourth order in $name guides" for (name, settings) in (
    ("full-vector", HARMONIC),
    ("sheared", (; SHEARED..., LOCAL...)),
)
    errors = map((8, 16)) do steps
        st, species = free_ion((0.6, 1.3, 0.7), 0.5, 0.25; settings...)
        ion = species[1]
        function energy()
            u, w = guide(ion.X[1][1], ion.X[3][1], st.g.L; settings...)
            return ion.vpar[1]^2 + ion.mu[1] * sqrt(1 + u^2 + w^2)
        end
        opening = energy()
        foreach(_ -> step!(st, species, 4 / steps), 1:steps)
        return abs(energy() - opening)
    end
    @test 1e-10 < errors[2] <= errors[1] / 10
end

@testset "Guide restart, schema $schema" for (schema, settings) in (
    (3, PLANAR),
    (4, LOCAL),
    (6, (; kinetic = true)),
    (7, (; VECTOR..., LOCAL...)),
    (20, HARMONIC),
    (21, (; second = true, FLR...)),
    (26, (; kinetic = true, SHEARED..., LOCAL...)),
)
    record(st, species) = H._checkpoint_state(st, species)
    st, species = loaded(; settings...)
    step!(st, species, 1 / 32)
    step!(st, species, 1 / 64)
    saved = deepcopy(record(st, species))
    @test saved.schema == schema
    (first_copy, first_species), (second_copy, second_species) =
        loaded(; settings...), loaded(; settings...)
    mktempdir() do dir
        raw, archive = joinpath(dir, "slab.chk"), joinpath(dir, "slab.run")
        save_checkpoint(raw, st, species)
        archive_run(archive, st, species; rng_seed = 0)
        load_checkpoint!(first_copy, first_species, raw)
        load_archive!(second_copy, archive)
    end
    step!(st, species, 1 / 32)
    for (target, markers) in ((first_copy, first_species), (second_copy, second_species))
        @test isequal(record(target, markers), saved)
        step!(target, markers, 1 / 32)
        @test isequal(record(target, markers), record(st, species))
    end
end
end # module
