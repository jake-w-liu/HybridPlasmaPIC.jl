# Pitch diffusion and pair relaxation of gyrocentres in an electrostatic slab. The laws are
# stated in docs/SLAB_GYROKINETIC.md.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
const H = HybridPlasmaPIC
const Q = H._exact_rational
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const CELLS, L, B0 = (3, 4, 3), (3.0, 2.0, 6.0), 1.25

# Cell, parallel velocity, magnetic moment and weight of each marker.
const FIRST = [
    ((1, 1, 0), 0.5, 0.25, 1.0),
    ((1, 1, 0), -0.25, 0.5, 2.0),
    ((1, 1, 0), 0.75, 0.125, 0.5),
    ((1, 1, 0), 1.0, 0.5, 0.0), # A tracer without weight has no partner.
    ((0, 2, 0), 0.5, 0.0, 0.5), # Two cold markers with one velocity have nothing to share.
    ((0, 2, 0), 0.5, 0.0, 1.0),
    ((0, 0, 0), -0.5, 0.0, 1.0),
]
const SECOND = [
    ((1, 1, 0), 0.25, 0.25, 2.0),
    ((1, 1, 0), -0.5, 0.125, 1.0),
    ((2, 0, 1), 0.5, 0.0, 1.0), # Four cold markers with different velocities.
    ((2, 0, 1), -0.25, 0.0, 1.0),
    ((0, 0, 0), 0.25, 0.0, 2.0),
    ((0, 0, 2), 0.75, 0.25, 3.0),
    ((2, 0, 1), 1.0, 0.0, 1.0),
    ((2, 0, 1), -0.75, 0.0, 1.0),
]

function build(options; charge = -1, equal = true)
    first_set = GyrocentreSet{Float64}(length(FIRST); q = 2, m = 3)
    species = [first_set, GyrocentreSet{Float64}(length(SECOND); q = charge)]
    for (p, rows, common) in zip(species, (FIRST, SECOND), (1, 1.5))
        for (i, (cell, v, mu, w)) in enumerate(rows)
            foreach(d -> p.X[d][i] = (cell[d] + (i + d) / 12) * L[d] / CELLS[d], 1:3)
            p.vpar[i], p.mu[i], p.weight[i] = v, mu, equal && w > 0 ? common : w
        end
    end
    settings = (; B0, nring = 3, collision_rng = Xoshiro(1), options...)
    return SlabGyrokineticPIC(FourierGrid(CELLS, L), species; settings...), species
end
model(options; keys...) = (run = build(options; keys...); init!(run...); run)

const KINETIC, ADIABATIC = (; permittivity = 0.25), (; Te = 2.0)
const PLANAR = (; mirror_amplitude = 0.5)
const VECTOR = (; mirror_amplitude = 0.5, mirror_y_amplitude = 0.75)
const LOCAL = (; polarization = :local_perpendicular)
const PITCH, PAIRS = (; pitch_collision_rate = 2.0^70), (; pair_collision_rate = 2.0^90)
const WEIGHTED = (; pair_collision_weighting = :weighted)
const CROSS = (; pair_collision_populations = (1, 2))
const REVERSED = (; pair_collision_populations = (2, 1))
const THERMAL = (; pair_collision_law = :mirror_thermal)

@testset "The pair rate resolves a fraction of one uniform interval" begin
    # Construct the cumulative uniform interval independently with exact
    # rationals. The first two seeds give one or more leading zero digits.
    function oracle(rng, p::T) where {T}
        lower, width = Q(0), Q(1)
        for _ = 1:24
            lower += width * Q(rand(rng, T))
            width /= big(2)^precision(T)
            lower >= Q(p) && return false
            lower + width <= Q(p) && return true
        end
        error("An IEEE binary probability must terminate within 24 digits")
    end
    first_zero = Xoshiro(0, 1 << 62, 0, 0)
    for T in (Float32, Float64), seed in (first_zero, Xoshiro(0, 0, 1, 0), Xoshiro(197))
        u = rand(copy(seed), T)
        width = eps(T) / 2
        for p in (nextfloat(zero(T)), width / 1024, width / 2, width, u, nextfloat(u), one(T))
            actual, reference, legacy = copy(seed), copy(seed), copy(seed)
            @test H._sg_pair_event(actual, p) == oracle(reference, p)
            @test actual == reference
            @test H._sg_pair_event(legacy, p, true) == (u < p)
            control = copy(seed)
            rand(control, T)
            @test legacy == control
        end
    end

    # One cross pair in a single common cell. Neither half needs shuffling.
    # Its first uniform is zero, and the next digit excludes the tiny rate.
    for T in (Float32, Float64)
        species = [GyrocentreSet{T}(1; q) for q in (1, -1)]
        for (k, p) in enumerate(species)
            p.X[3][1], p.mu[1], p.vpar[1] = k / 8, k / 16, k / 4
        end
        grid = FourierGrid((3, 3, 3), T.((3, 3, 3)))
        rate = T(2.0^(-precision(T) - 5))
        st = SlabGyrokineticPIC(
            grid,
            species;
            B0 = 1,
            nring = 4,
            permittivity = 1,
            collision_rng = copy(first_zero),
            pair_collision_rate = rate,
            CROSS...,
        )
        step!(init!(st), species, 1 / 32)
        @test st.pair.report[].relaxed_pairs == (0, 0)
        expected = copy(first_zero)
        @test all(!oracle(expected, -expm1(-rate / 64)) for _ = 1:2)
        @test st.pair.rng == expected
        saved = H._checkpoint_state(st, species)
        @test saved.configuration.pair_draw_policy === :xoshiro_refined_v1
        cfg = (; saved.configuration..., pair_draw_policy = :unknown)
        damaged = (; saved..., configuration = cfg)
        @test_throws "field policy differs" H._restore_checkpoint_state!(st, species, damaged)
        @test st.pair.rng == expected
    end
end

strength(tilt, z) = B0 * sqrt(1 + (tilt[1] * sinpi(2z / L[3]))^2 + (tilt[2] * cospi(2z / L[3]))^2)
each(f, species) = [f(p, i) for p in species for i in eachindex(p.mu)]
totals(labels, values) = [sum(values[findall(==(x), labels)]) for x in unique(labels)]
receipt(st) = st.pair === nothing ? st.pitch.report[] : st.pair.report[]

# Markers with the same label may form pairs: those of one cell and, without a cross law, of
# one population.
function groups(species, options)
    cross = haskey(options, :pair_collision_populations)
    return each(species) do p, i
        return (cross ? 0.0 : p.q, floor.(Int, getindex.(p.X, i) .* CELLS ./ L))
    end
end

# Exact kinetic energy and parallel momentum with the stored field strength of the guide.
function ledger(st, species)
    field(X) = st.mirror === nothing ? Q(B0) : H._sg_mirror_at(st.mirror, X, st.g, B0).B
    energies = each(species) do p, i
        perpendicular = Q(p.mu[i]) * field(getindex.(p.X, i))
        return Q(p.weight[i]) * (Q(p.m) * Q(p.vpar[i])^2 / 2 + perpendicular)
    end
    return sum(energies), sum(each((p, i) -> Q(p.weight[i]) * Q(p.m) * Q(p.vpar[i]), species))
end
function field_energy(st)
    energy = slab_gyrokinetic_diagnostics(st).energy
    electrons = get(energy, :vacuum_electric, energy.electron_response_free_energy)
    return energy.polarization + electrons
end

# The first number is the format of the checkpoint. The second one counts the pairs in half a
# step, and pitch diffusion has none.
const CASES = [
    ("pitch diffusion", 2, 0, (; ADIABATIC..., PITCH...)),
    ("planar pitch diffusion", 5, 0, (; ADIABATIC..., PLANAR..., LOCAL..., PITCH...)),
    ("vector pitch diffusion", 7, 0, (; KINETIC..., VECTOR..., PITCH...)),
    ("equal pairs", 9, 4, (; KINETIC..., PAIRS...)),
    ("weighted pairs", 11, 4, (; KINETIC..., PAIRS..., WEIGHTED...)),
    ("cross pairs", 12, 3, (; KINETIC..., PAIRS..., CROSS...)),
    ("equal mirror pairs", 10, 2, (; KINETIC..., PLANAR..., PAIRS...)),
    ("weighted mirror pairs", 13, 2, (; KINETIC..., VECTOR..., PAIRS..., WEIGHTED...)),
    ("cross mirror pairs", 14, 2, (; KINETIC..., PLANAR..., PAIRS..., REVERSED...)),
    ("thermal pairs", 19, 4, (; KINETIC..., PLANAR..., PAIRS..., THERMAL..., WEIGHTED...)),
    ("thermal cross pairs", 19, 3, (; KINETIC..., VECTOR..., PAIRS..., THERMAL..., CROSS...)),
]

@testset "A step at rest keeps the invariants of $(first(case))" for case in CASES
    _, format, pairs, options = case
    charge = haskey(options, :Te) ? 1 : -1
    equal = startswith(first(case), "equal")
    st, species = model(options; charge, equal)
    @test H._sg_checkpoint_schema(st) == format
    saved = H._sg_configuration(st)
    @test pairs == 0 ? saved.pitch_collision_rate == 2.0^70 : saved.pair_collision_rate == 2.0^90
    tilt = (get(options, :mirror_amplitude, 0), get(options, :mirror_y_amplitude, 0))
    energies() =
        each(species) do p, i
            return p.m * p.vpar[i]^2 / 2 + p.mu[i] * strength(tilt, p.X[3][i])
        end
    momenta() = each((p, i) -> p.m * p.vpar[i], species)
    energy, momentum, total, field = energies(), momenta(), ledger(st, species), field_energy(st)
    # In such a short interval no marker moves between the two halves of the collisions.
    positions = deepcopy(getfield.(species, :X))
    step!(st, species, 2.0^-70)
    @test getfield.(species, :X) == positions

    r = receipt(st)
    counts, heat, field_change, impulse = ntuple(k -> getfield(r, k), 4)
    @test (heat, impulse) == ledger(st, species) .- total
    @test Float64(field_change) ≈ field_energy(st) - field atol = 1e-12
    if pairs == 0
        # Each marker keeps its energy, and some markers scatter in both halves.
        @test energies() ≈ energy atol = 1e-14
        @test maximum(counts) <= count(momenta() .!= momentum) <= sum(counts)
    else
        @test counts == (pairs, pairs)
        w, places = each((p, i) -> p.weight[i], species), groups(species, options)
        @test totals(places, w .* energies()) ≈ totals(places, w .* energy) atol = 1e-14
        @test totals(places, w .* momenta()) ≈ totals(places, w .* momentum) atol = 1e-14
        @test (species[1].vpar[4], species[1].mu[4]) == (1, 0.5)
        if hasproperty(r, :perpendicular_energy_transfer)
            @test momenta() == momentum
            moved = sum(abs, w .* (energies() - energy)) / 2
            @test 0 < moved <= r.perpendicular_energy_transfer + 1e-14
        end
        # The first cell has more markers than partners. Random pairs still reach each marker.
        settled = energies()
        foreach(_ -> step!(st, species, 2.0^-70), 1:8)
        @test all((energies().!=settled)[[1, 2, 3, 8, 9]])
    end
    @test all(iszero, getfield(receipt(init!(st, species)), 1))
end

@testset "The two halves of $name enclose the motion" for (name, options) in (
    "pitch diffusion" => (; pitch_collision_rate = 1.0),
    "equal pairs" => PAIRS,
    "cross pairs" => (; PAIRS..., CROSS...),
)
    # A huge permittivity removes the field, so the displacement shows the velocity between
    # the two halves.
    st, species = model((; options..., permittivity = 2.0^60))
    velocity() = each((p, i) -> p.vpar[i], species)
    height() = each((p, i) -> p.X[3][i], species)
    before, z, start = velocity(), height(), groups(species, options)
    step!(st, species, 1.0)
    between = rem.(height() - z, L[3], RoundNearest)
    after, stop = velocity(), groups(species, options)
    changed(a, b) = count(abs.(a - b) .> 1e-9)
    counts = (changed(before, between), changed(between, after))
    @test all(>(0), counts)
    if st.pair === nothing
        @test receipt(st).scattered == counts
    else
        @test receipt(st).relaxed_pairs .* 2 == counts
        mass = each((p, i) -> p.m * p.weight[i], species)
        @test totals(start, mass .* between) ≈ totals(start, mass .* before) atol = 1e-12
        @test totals(stop, mass .* after) ≈ totals(stop, mass .* between) atol = 1e-12
    end
end

@testset "The pitch law has the first two decay rates of the Lorentz operator" begin
    # A deflection by the cosine 1 - b reduces the Legendre moments P1 and P2 of the velocity
    # to 1 - b and 1 - 3b + 3b^2/2. The operator reduces them to exp(-s) and exp(-3s) in the
    # time s = nu*h/2.
    for s in (2.0^-20, 1 / 16, 1.0)
        b, p = H._sg_pitch_law(Float64, 4s, 0.5)
        @test Float64(1 - p * b) ≈ exp(-s) atol = 4eps()
        @test Float64(1 - 3p * b + 3p * b^2 / 2) ≈ exp(-3s) atol = 4eps()
    end
    # v = 1/2 and vperp^2 = 2B*mu/m = 9/8 with the loss 1/4 and the azimuth cosine 1/2.
    v, mu = H._sg_pitch_row(Float64, 0.5, 0.75, 2.0, 1.5, Q(0.25), 0.5)
    @test v ≈ 0.375 + sqrt(0.25 * 1.75 * 1.125) / 2 rtol = 4eps()
    @test v^2 + 1.5mu ≈ 0.25 + 1.125 rtol = 4eps()
    # The speed is 1 + 3/4*eps, so rounding the result to 1 + eps would gain energy.
    loss = 3 * Q(eps()) / 4
    @test H._sg_pitch_row(Float64, 1.0, 1.5eps(), 2.0, 1.0, loss, 1.0) == (1, 1.5eps())
end

# Means over many draws against the exact mean and mean square, within five standard errors.
# The last entry of a draw is the defect of its conserved sums.
function check_means(draws, exact)
    for (k, (mean, square)) in enumerate(exact)
        found = sum(draw -> draw[k], draws) / length(draws)
        @test found ≈ mean atol = 5sqrt((square - mean^2) / length(draws))
    end
    @test maximum(last, draws) <= 1e-14
end
const UNIFORM = [(1 / 2, 1 / 3), (1 / 3, 1 / 5)] # A uniform share and its square.

@testset "Pairs share their energy as the microcanonical laws demand" begin
    st, _ = build((; KINETIC..., VECTOR..., THERMAL..., pair_collision_rate = 1.0))
    @test H._sg_collision_law(Float64, st.pair, 0.5) ≈ 1 - exp(-0.25)
    z, v, mu, w, m, q = (0.5, 2.5), (0.5, -0.25), (0.25, 0.5), (1, 2), (3, 2), (1 // 2, -1 // 2)
    rng, M, B = Xoshiro(3), m .* w, strength.(Ref((0.5, 0.75)), z)
    fields = H._sg_mirror_field.(Ref(st.mirror), z, L[3], B0)
    equal() = H._sg_pair_row(Float64, v..., Q(B0), Q(3), Q(0.375)^2 + Q(B0) / 4, rng)
    weighted(C; options...) =
        H._sg_weighted_pair_row(Float64, v..., mu..., Q.(M)..., C..., rng; options...)
    straight() = weighted(Q.(B0 .* w))
    jacobian = (Q(m[1]) / q[1], fields[1], Q(m[2]) / q[2], fields[2])
    curved() = weighted(Q.(w) .* getfield.(fields, :B); jacobian)
    for (draw, M, C) in ((equal, (3, 3), (B0, B0)), (straight, M, B0 .* w), (curved, M, B .* w))
        momentum(v) = sum(M .* v)
        energy(v, mu) = sum(M .* v .^ 2) / 2 + sum(C .* mu)
        # The relative velocity x in units of its limit has the density 1 - x^2 times the
        # effective field B + m*v/q*(b . curl b) of both markers, which is linear in x. The
        # curl of the direction (a1*sin(k*z), a2*cos(k*z), 1) gives b . curl b = a1*a2*k/W^2.
        mean = momentum(v) / sum(M)
        limit = sqrt(2 * (energy(v, mu) - sum(M) * mean^2 / 2) * sum(M) / prod(M))
        torsion = draw === curved ? 0.5 * 0.75 * 2pi / L[3] ./ (B ./ B0) .^ 2 : (0.0, 0.0)
        a = B .+ torsion .* m ./ q .* mean
        b = torsion .* m ./ q .* (M[2], -M[1]) .* limit ./ sum(M)
        c = (a[1] * a[2], a[1] * b[2] + a[2] * b[1], b[1] * b[2])
        integral(n) = isodd(n) ? 0.0 : 2 / (n + 1) - 2 / (n + 3)
        moment(n) = sum(j -> c[j+1] * integral(n + j), 0:2) / sum(j -> c[j+1] * integral(j), 0:2)
        draws = map(1:4000) do _
            va, vb, ma, mb = draw()
            x, share = (va - vb) / limit, C[1] * ma / (C[1] * ma + C[2] * mb)
            defect = abs(momentum((va, vb)) - momentum(v))
            defect += abs(energy((va, vb), (ma, mb)) - energy(v, mu))
            return (x, x^2, share, share^2, defect)
        end
        check_means(draws, [(moment(1), moment(2)), (moment(2), moment(4)), UNIFORM...])
    end
    # At fixed parallel velocities, only the perpendicular energy is shared.
    C = B .* w
    draws = map(1:4000) do _
        r = H._sg_perpendicular_pair_row(Float64, st.mirror, B0, L[3], z..., mu..., Q.(w)..., rng)
        moved, share = C[1] * (r.ma - mu[1]), C[1] * r.ma / sum(C .* mu)
        defect =
            abs(sum(C .* (r.ma, r.mb)) - sum(C .* mu)) + abs(abs(moved) - Float64(r.transfer))
        return (share, share^2, defect)
    end
    check_means(draws, UNIFORM)
end

@testset "Narrow mirror shells follow the conditional velocity measure" begin
    st, _ = build((; KINETIC..., VECTOR..., THERMAL..., PAIRS...))
    # At z=0 the metric is exactly 5/4, so both admission tests have
    # the same cutoff. The conditional law can be integrated directly.
    f = H._sg_mirror_field(st.mirror, 0.0, L[3], B0)
    B, τ = f.B, f.torsion
    @test B^2 == f.squared_B && τ > 0
    δ = Q(2.0^-16)
    for T in (Float32, Float64), edge in (-1, 0, 1)
        rng = Xoshiro(307 + edge)
        a, b = iszero(edge) ? (Q(1), Q(1)) : (Q(edge), Q(-edge))
        mean = iszero(edge) ? δ - B / τ : edge * (δ - 1 - B / τ)
        jacobian = (a, f, b, f)
        # Central shell y=x/δ has weight (1-y²)(1-δ²y²) on (-1,1).
        # The two end shells use y=(±x-1+δ)/δ with weight
        # y(1-y)(2-δ+δy)(2B+2τ(1-δ)+τδy) on (0,1).
        r, s = 2B + 2τ * (1 - δ), τ * δ
        coeff = ((2 - δ) * r, (2 - δ) * s + δ * r, δ * s)
        function integral(n)
            if iszero(edge)
                isodd(n) && return 0.0
                return 2 / ((n + 1) * (n + 3)) - 2Float64(δ)^2 / ((n + 3) * (n + 5))
            end
            return sum(j -> Float64(coeff[j]) / ((n + j + 1) * (n + j + 2)), 1:3)
        end
        moment(n) = integral(n) / integral(0)
        draws = map(1:4000) do _
            x, share = H._sg_jacobian_pair_sample(rng, T, jacobian, mean, Q(1), Q(1))
            y = iszero(edge) ? x / δ : (edge * x - 1 + δ) / δ
            admitted = all((a * τ * (mean + x), b * τ * (mean - x))) do change
                B + change > 0 && (change >= 0 || change^2 < f.squared_B)
            end
            inside = (iszero(edge) ? -1 : 0) < y < 1 && 0 <= share < 1
            z, split = Float64(y), Float64(share)
            return (z, z^2, split, split^2, z * split, !(admitted && inside))
        end
        check_means(
            draws,
            [
                (moment(1), moment(2)),
                (moment(2), moment(4)),
                UNIFORM...,
                (moment(1) / 2, moment(2) / 3),
            ],
        )
    end

    # In a rounded-up field, a small slope magnifies the difference
    # between the true support and the certified inner interval.
    # Use a unit tilt to make the represented sqrt(2) strictly too large.
    vector = (; mirror_amplitude = 1, mirror_y_amplitude = 1)
    tilted, _ = build((; KINETIC..., vector..., THERMAL..., PAIRS...))
    g = H._sg_mirror_field(tilted.mirror, 0.0, L[3], 1.0)
    @test g.B^2 > g.squared_B
    floor_B = g.squared_B / g.B
    scale = 100 * (g.B - floor_B) / g.torsion
    mean = -floor_B / g.torsion + δ * scale
    rng = Xoshiro(927)
    xs = map(1:128) do _
        j = (Q(1), g, Q(1), g)
        first(H._sg_jacobian_pair_sample(rng, Float64, j, mean, scale, scale))
    end
    @test any(x -> abs(x) > δ, xs)
    @test all(x -> (g.torsion * (mean - scale * abs(x)))^2 < g.squared_B, xs)
    for T in (Float32, Float64)
        seed = Xoshiro(0, 1 << 62, 0, 0)
        @test !H._sg_pair_density_accept(seed, T, Q(eps(T)) / 16, Q(1))
    end
end

@testset "Rounded velocities stay inside of the energy shell" begin
    unit = Q(eps())
    pair(a, b) = H._sg_pair_parallel(Float64, (a + b) / 2, a, b, (a - b)^2)
    # Nearest rounding moves both values outwards, so each takes one step back.
    @test pair(1 + 8unit / 5, 1 - 9unit / 10) == (1 + eps(), 1 - eps() / 2)
    @test pair(1 - 9unit / 10, 1 + 8unit / 5) == (1 - eps() / 2, 1 + eps())
    # Between neighbouring numbers there is only the mean.
    @test pair(1 + 3unit / 5, 1 + 2unit / 5) == (1, 1)
    @test pair(Q(1.5), Q(0.5)) == (1.5, 0.5)
end

@testset "A restart repeats both thermal collisions on a narrow shell" begin
    period = 2π
    function fresh()
        p = GyrocentreSet{Float64}(2; q = 1, m = 1)
        for (row, value) in zip(p.X, (0.125, 0.125, period / 4))
            fill!(row, value)
        end
        p.mu .= 1 / 1024
        p.vpar .= 1e-5 * sqrt(2sqrt(2) / 1024) - 2sqrt(2)
        st = SlabGyrokineticPIC(
            FourierGrid((3, 3, 3), (period, period, period)),
            [p];
            B0 = 1,
            Te = 1000,
            nring = 4,
            mirror_amplitude = 1,
            mirror_y_amplitude = 1,
            pair_collision_rate = 2.0^115,
            pair_collision_law = :mirror_thermal,
            collision_rng = Xoshiro(1),
        )
        return init!(st), st.owners
    end
    function advance!(st, species)
        p = only(species)
        f = H._sg_mirror_field(st.mirror, period / 4, period, 1.0)
        energy() = sum(v -> Q(v)^2 / 2, p.vpar) + f.B * sum(Q, p.mu)
        before = (energy(), sum(Q, p.vpar))
        step!(st, species, 2.0^-105)
        r = receipt(st)
        @test r.relaxed_pairs == (1, 1)
        @test (energy(), sum(Q, p.vpar)) .- before == (r.kinetic_rounding, r.parallel_rounding)
        @test H._sg_configuration(st).next_pair_proposal === :bounded_shell_v1
    end
    corrupt(s) = (; s..., configuration = (; s.configuration..., next_pair_proposal = :unknown))
    check_restart(fresh, advance!; refused = ["field policy differs" => corrupt])
end

@testset "A restart repeats the random numbers of the collisions" begin
    pitch(counts, heat) = H._SlabPitchReport(counts, Q(heat), Q(0), Q(0))
    pair(counts, moved) = H._SlabMirrorPairReport(counts, Q(0), Q(0), Q(0), Q(moved))
    check_restart(
        () -> model((; ADIABATIC..., pitch_collision_rate = 1.0); charge = 1),
        (st, species) -> step!(st, species, 0.25);
        refused = [
            "requires its pitch collision receipt" => s -> (; s..., last_pitch_collision = nothing),
            "pitch collision counts are invalid" =>
                s -> (; s..., last_pitch_collision = pitch((16, 0), 0)),
            "pitch collision receipt is invalid" =>
                s -> (; s..., last_pitch_collision = pitch((0, 0), 1)),
            "pitch collision receipt is invalid" =>
                s -> (; s..., last_pitch_collision = pitch((1, 0), Inf)),
            "original Julia runtime" => s -> (; s..., pitch_runtime = nothing),
            "requires a detached Xoshiro stream" => s -> (; s..., pitch_rng = nothing),
            "nonzero recurrence state" => s -> (; s..., pitch_rng = Xoshiro(0, 0, 0, 0, 0)),
        ],
    )
    check_restart(
        () -> model((; KINETIC..., PLANAR..., pair_collision_rate = 4.0)),
        (st, species) -> step!(st, species, 0.25);
        refused = [
            "requires its pair collision receipt" => s -> (; s..., last_pair_collision = nothing),
            "pair collision counts are invalid" =>
                s -> (; s..., last_pair_collision = pair((8, 0), 0)),
            "mirror pair transfer is invalid" =>
                s -> (; s..., last_pair_collision = pair((1, 0), -1)),
            "pair collision receipt is invalid" =>
                s -> (; s..., last_pair_collision = pair((0, 0), 1)),
            "pair collision receipt is invalid" =>
                s -> (; s..., last_pair_collision = pair((1, 0), Inf)),
        ],
    )
    # A step that fails after its first collisions gives the random numbers back. The model
    # draws them from a copy of the given generator.
    collision_rng = Xoshiro(2)
    run = model((; KINETIC..., PAIRS..., collision_rng))
    check_rejected(() -> step!(run..., 1e300), "RK stage is not representable", run...)
    step!(run..., 0.25)
    @test collision_rng == Xoshiro(2)
end

@testset "Collisions refuse rates, populations and results that they cannot represent" begin
    paired(; options...) = build((; KINETIC..., PAIRS..., options...))
    function tracers()
        st, species = build((; ADIABATIC..., PITCH...); charge = 1)
        species[2].weight .= 0
        options = (; ADIABATIC..., PAIRS..., CROSS..., collision_rng = Xoshiro(1))
        return SlabGyrokineticPIC(st.g, species; B0, options...)
    end
    pair, guided = first(paired()).pair, first(paired(; VECTOR..., THERMAL...))
    field, huge = H._sg_mirror_field(guided.mirror, 0.5, L[3], B0), big(10)^400 // 1
    perpendicular(mu, w) =
        H._sg_perpendicular_pair_row(Float64, nothing, B0, 1.0, 0.0, 0.0, mu, mu, w..., Xoshiro(1))
    backwards(v, mu, jacobian) = H._sg_weighted_pair_row(
        Float64,
        v,
        v,
        mu,
        mu,
        Q(1),
        Q(1),
        field.B,
        field.B,
        Xoshiro(1);
        jacobian,
    )
    check_inputs(
        "rate must be finite and positive" => () -> paired(; pair_collision_rate = -1),
        "requires an explicit Xoshiro" => () -> paired(; collision_rng = nothing),
        "equal positive weights" => () -> build((; KINETIC..., PAIRS...); equal = false),
        "two distinct population indices" => () -> paired(; pair_collision_populations = (1, 1)),
        "two distinct population indices" => () -> paired(; pair_collision_populations = (0, 1)),
        "two distinct population indices" => () -> paired(; pair_collision_populations = (1, 3)),
        "must contain a positive-weight gyrocentre" => tracers,
        "probability is not representable" => () -> H._sg_collision_law(Float64, pair, 0.0),
        "requires 0 < rate*dt/2 <= 1" => () -> H._sg_pitch_law(Float64, 1.0, 0.0),
        "requires 0 < rate*dt/2 <= 1" => () -> H._sg_pitch_law(Float64, 1.0, 2.5),
        "interval is not representable" => () -> H._sg_pitch_law(Float64, 1e-200, 1e-200),
        "parallel velocity is not representable" =>
            () -> H._sg_pitch_row(Float64, 0.0, 1e300, 1e-300, 1e300, Q(0.5), 1.0),
        "magnetic moment is not representable" =>
            () -> H._sg_pitch_row(Float64, 1.0, 0.0, 1.0, 1e-320, Q(0.5), 0.0),
        "pair velocity is not representable" =>
            () -> H._sg_pair_parallel(Float64, huge, huge, huge, Q(0)),
        "pair moment is not representable" => () -> H._sg_pair_moments(Float64, huge, Q(1)),
        "mirror gyrocentre pair moment" => () -> perpendicular(1e308, (Q(1), Q(1e10))),
        "no admissible positive B*par shell" =>
            () -> backwards(-1.0, 1e-3, (Q(1000), field, Q(1000), field)),
    )
    for (message, change) in (
        "workspace population count changed" => pair -> pop!(pair.mu),
        "workspace marker count changed" => pair -> pop!(pair.radius[1]),
        "pair grouping workspace geometry changed" => pair -> pop!(pair.order),
    )
        run = model((; KINETIC..., PAIRS...))
        change(run[1].pair)
        @test_throws message step!(run..., 0.25)
    end
end
