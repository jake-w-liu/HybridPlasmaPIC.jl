# The regression in test/integrators checks the collision receipts and rejection.
# This independent driver also compares every value in both public restart formats.
using HybridPlasmaPIC, FFTW, Random, Serialization, Test
include("../../source_restart.jl")
FFTW.set_num_threads(1)
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

function initial(T, cell, drift)
    g = FourierGrid((4,), (one(T),))
    species = [ParticleSet{1,T}(1; q, m = 1 / 1024) for q in (-1, 1)]
    weight = 128floatmin(T)
    for (s, p) in enumerate(species)
        p.id .= s
        p.weight .= weight / 64
        p.x[1] .= 1 / 8
    end
    heat = T(0.75) * abs(drift[1])
    bath = (inventory = weight, velocity = drift, thermal_energy = heat)
    options = if cell
        (; neutral_cell_baths = fill(bath, 4))
    else
        (; neutral_inventory = weight, neutral_velocity = drift, neutral_thermal_energy = heat)
    end
    st = IonizingElectrostaticPIC(
        g,
        species;
        cross_section = 8,
        E_iz = 0,
        rng = Xoshiro(121),
        options...,
    )
    return init!(st, species), species
end

function check_range(T, cell, path)
    v = ldexp(one(T), exponent(floatmax(T)))
    drift = (-v, zero(T), zero(T))
    rng = Xoshiro(121)
    z = ntuple(_ -> randn(rng, T), 3)
    exact = T.(Q.(drift) .+ Q(v) .* Q.(z))
    @assert all(isfinite, exact) && !isfinite(v * z[1])
    st, species = initial(T, cell, drift)
    step!(st, species, T(1 / 8))
    @assert st.last.events == 1
    @assert all(p -> Tuple(w[2] for w in p.v) == exact, species)
    @assert st.last.neutral == Q(species[1].weight[1])
    @assert st.last.recoil == (0, 0, 0) && st.last.kinetic_loss == 0
    @assert st.last.birth_phase_momentum == (0, 0, 0) && st.last.birth_phase_energy == 0
    @assert st.last.field_rounding == 0
    save_checkpoint(path, st, species)
    archive_run(path * ".archive", st, species; rng_seed = 121)
    for (load!, file) in ((load_checkpoint!, path), (load_archive!, path * ".archive"))
        dest = initial(T, cell, drift)
        load!(dest..., file)
        @assert same(H._checkpoint_state(st, species), H._checkpoint_state(dest...))
    end
    rejected = initial(T, cell, (v, zero(T), zero(T)))
    before = deepcopy(H._checkpoint_state(rejected...))
    @test_throws "targets must be finite" step!(rejected..., T(1 / 8))
    @assert same(before, H._checkpoint_state(rejected...))
    println((; T, cell, exact, pair = true, raw = true, archive = true, rollback = true))
end

mktempdir() do folder
    for T in (Float32, Float64), cell in (false, true)
        check_range(T, cell, joinpath(folder, "state"))
    end
end
