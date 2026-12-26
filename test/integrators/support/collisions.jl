# What the tests of all models with colliding particles need.
using LinearAlgebra, Random
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

const LOGARITHMS = [1.0 0.6; 0.6 2.0]

"Return the exact energy of the particles and the three components of their momentum."
function totals(species)
    moment(ps, f) = Q(ps.m) * sum(Q.(ps.weight) .* f)
    energy = sum(ps -> moment(ps, sum(v -> Q.(v) .^ 2, ps.v)) / 2, species)
    return [energy; [sum(ps -> moment(ps, Q.(ps.v[c])), species) for c = 1:3]]
end
flat(b) = [b.energy; b.momentum...]

"The next number tells whether two generators have the same state."
next(rng) = rand(copy(rng), UInt64)

# The Xoshiro state after 14,356,142 Float32 draws from seed 86 puts zero
# and 0.44684952 at the two weight decisions. The first 24 bits alone
# would kick the heavy ion. Its probability is only 2^-32.
function rare_recoil()
    rng = Xoshiro(
        0xc17706417807fdf7,
        0x12eb09eee08f2878,
        0xc786bf35757b2ead,
        0x378655c0f3a3385f,
        0x948c90cf2d44e76d,
    )
    grid = FourierGrid((4,), (4.0f0,))
    light = 2.0f0^-32
    species = [ParticleSet{1,Float32}(1; q, m = 1) for q in (-light, 1.0f0)]
    for ps in species
        ps.x[1][1] = 0.375
    end
    species[2].weight[1] = light
    species[2].v[3][1] = 1
    logs = Float32[0 2.0^75; 2.0^75 0]
    options = (; dt = 1.0f0 / 16, rng, coulomb_log = logs, epsilon0 = 1, weight_to_number = 1)
    return grid, species, options
end

function check_recoil_replay(st, species, message; legacy = 2)
    init!(st, species)
    save() = H._checkpoint_state(st, species)
    old(state) = merge(state, (split_policy = legacy,))
    @test save().split_policy == legacy + 2
    H._restore_checkpoint_state!(st, species, old(save()))
    step!(st, species, 0)
    @test save().split_policy == legacy
    @test_throws ArgumentError step!(st, species, -1)
    @test save().split_policy == legacy
    step!(st, species, st.dt)
    # With the zero draw refined, only the weak field of the two charges
    # (each 2^-32) can change the heavy velocity. The old kick was 0.24.
    @test abs(species[1].v[3][1]) < eps(Float32)
    saved = save()
    @test saved.split_policy == legacy + 2
    check_damage((st, species), message => old)
    H._restore_checkpoint_state!(st, species, saved)
    # No ambiguous weight digit occurs in the next interval. Its witness
    # is also a valid legacy record and survives an immediate resave.
    step!(st, species, st.dt)
    # The inner checkpoint writer borrows particle arrays until serialization.
    historical = deepcopy(old(save()))
    H._restore_checkpoint_state!(st, species, historical)
    step!(st, species, 0)
    @test isempty(differences(contents(save()), contents(historical)))
    step!(st, species, st.dt)
    @test save().split_policy == legacy + 2
    H._restore_checkpoint_state!(st, species, historical)
    init!(st, species)
    @test save().split_policy == legacy + 2
end

"Give the particles the velocities after the fields have acted on them for the time `dt`."
function kick!(ps, E, B, g, shape, dt)
    e, b = map(field -> gather_vector!(map(zero, ps.v), field, ps, g, shape), (E, B))
    a = Float64(dt) * ps.q / 2ps.m
    for p in eachindex(ps.weight)
        e_p, b_p, v = (Float64[f[p] for f in F] for F in (e, b, ps.v))
        # The new velocity w solves w = v + 2a*(e + (v + w)/2 x b).
        turn = a * [0 b_p[3] -b_p[2]; -b_p[3] 0 b_p[1]; b_p[2] -b_p[1] 0]
        w = (I - turn) \ ((I + turn) * v + 2a * e_p)
        foreach((f, x) -> f[p] = x, ps.v, w)
    end
end

# Particles collide with the velocities that they have at the time of the fields. `shift!(1)`
# leads to that time and `shift!(-1)` back. Return the energy that the collisions give to these
# velocities and to the stored ones.
function collide_in_phase!(collide!, shift!, species)
    before = totals(species)[1]
    shift!(1)
    synchronous = totals(species)[1]
    collide!()
    gain = totals(species)[1] - synchronous
    shift!(-1)
    return [gain, totals(species)[1] - before]
end
