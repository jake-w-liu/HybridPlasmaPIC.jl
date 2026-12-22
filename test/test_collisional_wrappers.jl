using HybridPlasmaPIC, Random, Test

# One periodic box with an electron and an ion population of equal weights and equal and
# opposite charges.
function relaxation_state(
    cells,
    charge,
    velocities,
    weight;
    width = 1.0,
    masses = (1.0, 4.0),
    settings...,
)
    g = FourierGrid((cells,), (cells * width,))
    count = length(first(first(velocities)))
    species = map(zip((-charge, charge), masses, velocities)) do (q, m, v)
        ps = ParticleSet{1,Float64}(count; q, m)
        ps.x[1] .= width .* (mod.(0:count-1, cells) .+ 1 / 2)
        foreach(copyto!, ps.v, v)
        fill!(ps.weight, weight)
        return ps
    end
    st = CollisionalElectrostaticPIC(
        ElectrostaticPIC(g, species),
        species;
        epsilon0 = 1.0,
        weight_to_number = 1.0,
        settings...,
    )
    init!(st, species)
    return st, species
end

@testset "Pair deflection follows the sampled law with the $split split" for split in (
    :field_then_coulomb,
    :coulomb_verlet_coulomb,
)
    # Each cell holds one pair. Cells of width 2^20 keep it there, and charges of 2^-20
    # remove the field, so only collisions turn the relative velocity g = v1 - v2.
    pairs, charge, width, h, mu = 4096, 2.0^-20, 2.0^20, 1 / 4, 4 / 5
    halves = split === :coulomb_verlet_coulomb ? 2 : 1
    velocities = map(v -> (zeros(pairs), zeros(pairs), fill(v, pairs)), (0.8, -0.2))
    for collisions in (2, 8)
        # tan(theta/2) is normal with this variance. The total variance is 2/5.
        variance = 2 / 5 / collisions
        coulomb_log = variance * 8π * mu^2 * width / (charge^4 * h / halves)
        rng = Xoshiro(collisions)
        settings = (; width, dt = h, rng, coulomb_log, split)
        st, species = relaxation_state(pairs, charge, velocities, 1.0; settings...)
        foreach(_ -> step!(st, species, h), 1:collisions÷halves)
        g = map(.-, species[1].v, species[2].v)
        @test maximum(abs, sqrt.(g[1] .^ 2 .+ g[2] .^ 2 .+ g[3] .^ 2) .- 1) <= 64 * eps()
        # The direction is a random walk on the sphere, so the mean of each Legendre
        # polynomial is the product of its one-collision means.
        nodes = (-576:576) ./ 64
        density = exp.(-nodes .^ 2 ./ 2)
        for legendre in (identity, c -> (3 * c^2 - 1) / 2)
            turned = legendre.((1 .- variance .* nodes .^ 2) ./ (1 .+ variance .* nodes .^ 2))
            expected = (sum(density .* turned) / sum(density))^collisions
            sample = legendre.(g[3])
            average = sum(sample) / pairs
            deviation = sqrt(sum(abs2, sample .- average) / pairs)
            @test abs(average - expected) <= 5 * deviation / sqrt(pairs)
        end
    end
end

@testset "Long collisions reach one Maxwellian temperature" begin
    # One cell has no field. Both populations start with a single speed, where the ratio
    # <v^4>/<v^2>^2 is 1, and with an electron temperature four times the ion temperature.
    count, h = 6000, 1 / 4
    start = Xoshiro(5)
    velocities = map((2.0, 0.5)) do speed
        v = ntuple(_ -> randn(start, count), 3)
        norm = sqrt.(v[1] .^ 2 .+ v[2] .^ 2 .+ v[3] .^ 2)
        map(a -> speed .* a ./ norm, v)
    end
    # The variance of a pair is 0.1/(mu^2*g^3) in each half.
    settings = (; dt = h, rng = Xoshiro(6), coulomb_log = 0.1 * 8π * 2 / h)
    split = :coulomb_verlet_coulomb
    st, species = relaxation_state(1, 1.0, velocities, 1 / count; settings..., split)
    square(ps) = ps.v[1] .^ 2 .+ ps.v[2] .^ 2 .+ ps.v[3] .^ 2
    temperature(ps) = ps.m * sum(square(ps)) / 3count
    flatness(ps) = count * sum(abs2, square(ps)) / sum(square(ps))^2
    total() = sum(temperature, species)
    drift() = [sum(ps -> ps.m * sum(ps.v[c]) / count, species) for c = 1:3]
    energy, momentum = total(), drift()
    @test temperature(species[1]) ≈ 4 * temperature(species[2])
    foreach(_ -> step!(st, species, h), 1:100)
    samples = map(1:100) do _
        step!(st, species, h)
        [temperature(species[1]) / temperature(species[2]), flatness.(species)...]
    end
    # Over 24 seeds of a port with 2000 markers these averages spread by at most 0.0163,
    # which is 0.0094 with 6000 markers. The limit is five times that.
    @test maximum(abs, sum(samples) ./ 100 .- [1, 5 / 3, 5 / 3]) <= 0.05
    @test abs(total() / energy - 1) <= 1e-11 && maximum(abs, drift() .- momentum) <= 1e-11
end

@testset "Scattering damps a plasma wave with the $split split" for (split, order) in (
    (:field_then_coulomb, 1.0),
    (:coulomb_verlet_coulomb, 1.5),
)
    lie = split === :field_then_coulomb
    # Electrons cross a long wave at speed 1 over heavy ions at rest. The plasma frequency
    # is one and the box is too long for the markers to leave their cells.
    cells, count, width, rate, stop = 8, 8 * 4096, 2.0^20, 1 / 10, 8
    angle = 2π / cells
    # Response of the spectral field and CIC gather to markers at the cell centers.
    response = sin(angle) / angle
    mode = [sin(angle * (mod(k, cells) + 1 / 2)) for k = 0:count-1]
    amplitude(a) = 2 * sum(a .* mode) / count
    still = ntuple(_ -> zeros(count), 3)
    function wave(h, size)
        velocities = ((size .* mode, ones(count), zeros(count)), still)
        # A collision over the time t has the variance rate*t/2 at unit speed.
        logarithm = 4π * rate
        st, species = relaxation_state(
            cells,
            1.0,
            velocities,
            cells * width / count;
            width,
            masses = (1.0, 2.0^40),
            dt = h,
            rng = Xoshiro(11),
            coulomb_log = [0.0 logarithm; logarithm 0.0],
            split,
        )
        return map(1:round(Int, stop / h)) do _
            step!(st, species, h)
            amplitude(species[1].v[1])
        end
    end
    # Linear moments of the electrons: mean velocity u, correlation w of the speed change
    # with the direction cosine, mean squared cosine q and displacement d. The scattering
    # rate falls as the inverse cube of the speed, which couples w to u.
    nodes = (-576:576) ./ 64
    density = exp.(-nodes .^ 2 ./ 2) ./ sum(exp.(-nodes .^ 2 ./ 2))
    function scatter((u, w, q, d), variance)
        spread = 1 .+ variance .* nodes .^ 2
        cosine = 2 ./ spread .- 1
        first_mean = sum(density .* cosine)
        second_mean = sum(density .* (3 .* cosine .^ 2 .- 1)) / 2
        slope = -2 * sum(density .* nodes .^ 2 ./ spread .^ 2)
        mixed = first_mean * u - 3 * variance * slope * w
        return (mixed, first_mean * w, 1 / 3 + (q - 1 / 3) * second_mean, d)
    end
    kick((u, w, q, d), h) = (u - response * d * h, w - response * d * q * h, q, d)
    function split_step(state, h)
        if lie
            # The field is zero at the start, so the first kick needs no half interval.
            u, w, q, d = kick(state, h)
            return scatter((u, w, q, d + h * u), rate * h / 2)
        end
        u, w, q, d = kick(scatter(state, rate * h / 4), h / 2)
        return scatter(kick((u, w, q, d + h * u), h / 2), rate * h / 4)
    end
    # The same moments in continuous time, with classical fourth-order steps.
    slopes((u, w, q, d)) =
        (-response * d - rate * (u - 3w), -response * d * q - rate * w, -rate * (3q - 1), u)
    function continuous(time)
        y, h = (1.0, 0.0, 0.0, 0.0), 1 / 256
        for _ = 1:round(Int, time / h)
            a = slopes(y)
            b = slopes(y .+ h / 2 .* a)
            c = slopes(y .+ h / 2 .* b)
            e = slopes(y .+ h .* c)
            y = y .+ h / 6 .* (a .+ 2 .* b .+ 2 .* c .+ e)
        end
        return first(y)
    end
    errors = map((1.0, 0.5)) do h
        # Opposite waves with one random stream share most of their sampling noise.
        measured = (wave(h, 1 / 20) .- wave(h, -1 / 20)) .* 10
        state = (1.0, 0.0, 0.0, 0.0)
        expected = map(measured) do _
            state = split_step(state, h)
            first(state)
        end
        # Over 48 seeds of an independent port the spread at one time is at most 0.006.
        @test maximum(abs, measured .- expected) <= 0.03
        # The Lie split ends with velocities half a step behind.
        abs(last(measured) - continuous(lie ? stop - h / 2 : stop))
    end
    # The port gives orders from 1.52 to 1.92 for the first-order Lie split, whose order
    # falls toward one at smaller steps, and from 1.87 to 2.47 for the synchronous split.
    @test errors[1] > 2^order * errors[2]
end
