# Kinetic ions and massless electrons in a solid torus.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/saved_states.jl")
include("support/toroidal_solid.jl")

const report, snapshot = toroidal_solid_diagnostics, toroidal_solid_hybrid_snapshot
const BOXED = toroidal_solid_topology(BOX)
const CELLS = eachindex(BOXED.triangles)
const Q = Rational{BigInt}

# Turn the components (R, phi, Z) of a vector at a toroidal angle into Cartesian ones.
function cartesian(v, turn)
    sine, cosine = sincospi(2turn)
    return [cosine * v[1] - sine * v[2], sine * v[1] + cosine * v[2], v[3]]
end

@testset "Fields and ions satisfy the equations of motion" begin
    rng, t = Xoshiro(1), BOXED
    psi = [randn(rng, length(t.free)); zeros(length(t.wall))]
    flux, mu, background = randn(rng, length(CELLS)), 2, 1 / 4
    # Two species with one marker in each triangle, at a different place and angle.
    laws = ((q = 1.0, m = 0.5, turn = 1 / 8), (q = 2.0, m = 3.0, turn = 5 / 7))
    places = [[(l = rand(rng, 3) .+ 0.2; Tuple(l ./ sum(l))) for _ in CELLS] for _ in laws]
    speeds = [[randn(rng, 3) for _ in CELLS] for _ in laws]
    weights = [1 .+ rand(rng, length(CELLS)) for _ in laws]
    ions = map(laws, places, speeds, weights) do law, place, speed, weight
        points = [mixture(place[k], corners(t, k)) for k in CELLS]
        return markers(points, map(v -> cartesian(v, law.turn), speed); weight, law...)
    end
    st = ToroidalSolidHybridPIC(
        BOX,
        collect(ions);
        poloidal_flux = psi,
        toroidal_flux = flux,
        permeability = mu,
        background_charge_density = background,
    )
    s, d = snapshot(st), report(st)
    @test all(c -> s.ions[2].v[c] ≈ ions[2].v[c], 1:3)
    keys = Any[t.free; s.edges]
    charge = zeros(length(psi))
    for (law, place, weight) in zip(laws, places, weights), k in CELLS
        charge[collect(t.triangles[k])] .+= law.q * weight[k] .* place[k]
    end
    @test Float64.(s.ion_charge) ≈ charge
    @test Float64(d.total_ion_charge) ≈ sum(charge)
    density = background .+ charge ./ Float64.(t.volume)

    function B(k, at)
        toroidal = flux[k] / sum(l -> (p = functions_at(t, k, l); p.volume / (2pi * p.R^2)), POINTS)
        return combined(at, :curl, t.free, psi) + [0, toroidal / at.R, 0]
    end
    J(at) = combined(at, :value, keys, s.relative_current)
    E(at) = combined(at, :value, keys, s.electric)
    law(integrand) = tested(integrand, t, keys)
    # The electrons carry the part of the current that the ions do not carry.
    current = law((k, lambda, at, w) -> along(B(k, at), w.curl) / mu)
    for (law, place, speed, weight) in zip(laws, places, speeds, weights), k in CELLS
        at = functions_at(t, k, place[k])
        for (i, key) in enumerate(keys)
            haskey(at.found, key) || continue
            current[i] -= law.q * weight[k] * along(speed[k], at.found[key].value)
        end
    end
    @test gap(law((k, lambda, at, w) -> along(J(at), w.value)), current) <= 1e-13
    hall(k, lambda, at) = times(J(at), B(k, at)) / sum(lambda .* density[collect(t.triangles[k])])
    right = law((k, lambda, at, w) -> along(hall(k, lambda, at), w.value))
    @test gap(law((k, lambda, at, w) -> along(E(at), w.value)), right) <= 1e-13

    # Two short steps extrapolate to the rates with an error of order h^2.
    saved, h = H._tsl_checkpoint_snapshot(st), 2.0^-14
    function slope(dt)
        after = snapshot(step!(H._tsl_restore!(st, saved), dt))
        change(new, old) = Float64.((new .- old) ./ dt)
        magnetic = change(after.poloidal_flux, s.poloidal_flux), change(after.toroidal_flux, flux)
        return magnetic, map((new, old) -> map(change, new.v, old.v), after.ions, s.ions)
    end
    (field, motion), (half, halved) = slope(h), slope(h / 2)
    extrapolated(a, b) = 2 .* b .- a
    @test gap(extrapolated(field[1], half[1])[t.free], -s.electric[t.free]) <= 1e-6
    circulation = map(CELLS) do k
        at = functions_at(t, k, POINTS[1])
        return -combined(at, :curl, keys, s.electric)[2] * 3 * at.volume / (2pi * at.R)
    end
    @test gap(extrapolated(field[2], half[2]), circulation) <= 1e-6
    for (n, law) in enumerate(laws)
        expected = map(CELLS) do k
            at = functions_at(t, k, places[n][k])
            force = E(at) + times(speeds[n][k], B(k, at))
            return law.q / law.m * cartesian(force, law.turn)
        end
        found = map(extrapolated, motion[n], halved[n])
        @test gap(reduce(hcat, found), permutedims(reduce(hcat, expected))) <= 1e-6
    end
end

# Slow ions at the centroids carry the charge of a uniform plasma.
function plasma(; scale = 1 / 32, options...)
    velocity = [(k % 3 == 0 ? 2 : -1, iseven(k) ? 4 : -4, k % 4 < 2 ? 2 : -2) for k in CELLS]
    places = [Tuple(centroid(BOXED, k)) for k in CELLS]
    weight = [triangle_volume(BOXED, k) for k in CELLS]
    return ToroidalSolidHybridPIC(
        BOX,
        markers(places, velocity; weight, scale);
        poloidal_flux = [(1 - x^2) * (1 - z^2) / 4 for (x, z) in BOXED.meridian],
        toroidal_flux = [1.5 * 2 / 7 / (3 + centroid(BOXED, k)[1]) for k in CELLS],
        options...,
    )
end

@testset "Energy, canonical momentum and flux are kept" begin
    energy(d) = d.magnetic_energy + d.ion_kinetic_energy
    (_, coarse), (st, fine) = drift(plasma, energy, 1 / 8, 1), drift(plasma, energy, 1 / 8, 2)
    # Only the error of the time integration changes the energy while no ion leaves its triangle.
    @test 16 < coarse / fine < 40
    # Fast ions cross into other triangles.
    fast() = plasma(; scale = 1 / 4, background_charge_density = 1)
    start, st = snapshot(fast()), fast()
    foreach(_ -> step!(st, 1 / 8), 1:4)
    s, d = snapshot(st), report(st)
    p = only(s.ions)
    cell(p, i) = H._tsm_locate_index(BOX, (Q(p.x[1][i]), Q(p.x[2][i])))[1]
    @test count(i -> cell(p, i) != cell(only(start.ions), i), eachindex(p.weight)) >= 2
    @test s.canonical_momentum == start.canonical_momentum
    @test sum(s.toroidal_flux) == sum(start.toroidal_flux) == d.toroidal_flux
    @test sum(s.ion_charge) == sum(Q, p.weight) == d.total_ion_charge
    # The exact sums do not grow with the radii of the ions and of the mesh.
    digits(x) = ndigits(denominator(x); base = 2)
    @test maximum(digits, (energy(d), values(d.cumulative_work)...)) <= 1200
    for i in eachindex(p.weight)
        sine, cosine = sincospi(2 * p.x[3][i])
        psi = toroidal_solid_gather(BOX, s.poloidal_flux, ntuple(d -> p.x[d][i], 3))
        momentum = (3 + p.x[1][i]) * (cosine * p.v[2][i] - sine * p.v[1][i]) + psi
        @test abs(momentum - only(s.canonical_momentum)[i]) <= 16eps()
    end
end

@testset "A compressional wave turns by the Hall drift" begin
    # A small dipole F = R*Bphi = 3*(1 + a*z*(3 - r^2)/2) crosses a cold uniform plasma. A
    # Zernike Galerkin solution of the linear continuous equations gives its remaining
    # amplitude, and the X dipole made by Hall drift alone, at t = 1/2.
    exact, amplitude = (0.485, 0.2235), 2.0^-20
    coarse, fine = map(((2, 8), (3, 12)), (2, 4)) do counts, steps
        mesh = disk(counts)
        t = toroidal_solid_topology(mesh)
        cells = eachindex(t.triangles)
        size = [functions_at(t, k, POINTS[1]) for k in cells]
        area = [3 * at.volume / (2pi * at.R) for at in size]
        center = [centroid(t, k) for k in cells]
        places = map(cells) do k
            # One marker at the volume centroid gives every vertex the same density.
            radius = 3 .+ first.(corners(t, k))
            share = (sum(radius) .+ radius) ./ (4 * sum(radius))
            return mixture(share, corners(t, k))
        end
        weight = 2pi .* area .* (3 .+ first.(center))
        dipole = [z * (3 - x^2 - z^2) / 2 for (x, z) in center]
        shape = toroidal_solid_hall_fields(ToroidalSolidHall(mesh)).toroidal_flux_weights
        st = ToroidalSolidHybridPIC(
            mesh,
            markers(places, fill((0, 0, 0), length(cells)); q = 4, weight);
            toroidal_flux = 3 .* (1 .+ amplitude .* dipole) .* shape,
        )
        foreach(_ -> step!(st, 1 / 2 / steps), 1:steps)
        wave = (snapshot(st).toroidal_flux ./ 3 .- shape) ./ amplitude
        remaining = sum(wave .* dipole) / sum(dipole .^ 2 .* shape)
        turned = sum(wave .* first.(center)) / sum(dipole .* last.(center) .* shape)
        return abs.((remaining, turned) .- exact)
    end
    # The errors of an independent port are 0.0963 and 0.0392, then 0.0422 and 0.0094.
    @test all(fine .< (0.044, 0.011))
    @test all(log.(coarse ./ fine) ./ log(3 / 2) .> 1.9)
end

@testset "A restart repeats the run" begin
    none(rows) = rows[1:0]
    check_restart(
        plasma,
        st -> step!(st, 1 / 32);
        refused = [
            "family or phase differs" => put(2, :schema),
            "closure or ion inventory differs" => put(raise, :configuration, :permeability),
            "nonzero clock" => put(0, :step),
            "magnetic cochains differ" => put(none, :state, :magnetic),
            "nodal charge differs" => put(-, :state, :charge, 1),
            "electric or current cochains differ" => put(none, :state, :electric),
            "canonical inventory differs" => put(none, :canonical),
            "canonical momentum differs" => put(none, :canonical, 1),
            "particle population differs" => put(none, :state, :motion),
            "coordinates or velocities differ" => put(raise, :state, :motion, 1, :x, 3, 1),
            "charge or residual receipt differs" => put(-, :state, :kinetic_energy),
            "flux or cumulative work does not close" => put(raise, :initial_energy),
            "lacks its opening" => put(nothing, :opening),
            "opening flux or energy differs" =>
                put(o -> H._TSLOpening(o.motion, put(raise, 1)(o.magnetic)), :opening),
            "work or continuity differs" => put(raise, :last_continuity),
            "differ from replay" => put(nextfloat, :state, :motion, 1, :radial, 1),
        ],
    )
    # A file can also hold the state before the first step.
    st = plasma()
    saved = H._tsl_checkpoint_snapshot(st)
    H._tsl_restore!(step!(st, 1 / 32), saved)
    @test isempty(differences(saved_state(st), saved_state(plasma())))
    @test isempty(differences(saved_state(init!(step!(plasma(), 0))), saved_state(st)))
end

@testset "Replay checks the carried momentum before rounding the velocity" begin
    ion = markers([(0.0, 0.5)], [(0, 1, 0)])
    st = ToroidalSolidHybridPIC(BOX, ion; background_charge_density = 1)
    saved = H._tsl_checkpoint_snapshot(st)
    @test only(only(saved.canonical)) == 3
    for delta in (1 // big(2)^256, 1 // big(3)^160)
        damaged = put(x -> x + delta, :canonical, 1, 1)(saved)
        @test H._tsh_short(only(only(damaged.canonical)) / 3) == 1
        @test_throws "canonical momentum differs" H._tsl_restore!(st, damaged)
    end
    @test H._tsl_checkpoint_snapshot(st) == saved
    # A different seed with the same inventory can restore this momentum.
    ion.v[2][1] = 0
    other = ToroidalSolidHybridPIC(BOX, ion; background_charge_density = 1)
    @test iszero(only(only(snapshot(other).canonical_momentum)))
    for model in (st, H._tsl_restore!(other, saved))
        for delta in (1 // big(2)^256, 1 // big(3)^160, 1)
            model.canonical[1][1] += delta
            @test_throws "canonical momentum differs" snapshot(model)
            @test_throws "canonical momentum differs" report(model)
            @test_throws "canonical momentum differs" step!(model, 1 / 32)
            @test_throws "canonical momentum differs" init!(model)
            model.canonical[1][1] -= delta
            @test H._tsl_checkpoint_snapshot(model) == saved
        end
    end
    # The binary rounding rule sometimes keeps one extra digit.
    @test H._tsl_checkpoint_momentum(H._tsh_short(Q(7 // 6)))
end

@testset "The fixed ion inventory agrees with the checkpoint" begin
    st = plasma()
    saved = H._tsl_checkpoint_snapshot(st)
    p = only(st.ions)
    for column in (p.id, p.tag, p.weight)
        value = column[1]
        column[1] += 1
        @test_throws "ion inventory changed" snapshot(st)
        @test_throws "ion inventory changed" step!(st, 1 / 32)
        @test_throws "ion inventory changed" H._tsl_restore!(st, saved)
        column[1] = value
        @test H._tsl_checkpoint_snapshot(st) == saved
    end
end

@testset "Refused steps and inputs" begin
    st = step!(plasma(), 1 / 32)
    check_rejected(() -> step!(st, -1), "timestep must be nonnegative", st)
    check_rejected(() -> step!(st, 64), "outside the imported solid toroidal polygon", st)
    st._busy[] = true
    @test_throws "already has an active operation" step!(st, 1)
    ion(; options...) = markers([(0.0, 0.5)], [(0, 0, 0)]; options...)
    refused(message, ions = ion(); options...) =
        message => () -> ToroidalSolidHybridPIC(BOX, ions; options...)
    check_inputs(
        refused("requires ordered ion populations", ParticleSet{3,Float64}[]),
        refused("finite positive ion factors", ion(; q = -1)),
        refused("nonnegative marker weights", ion(; weight = -1)),
        refused("roles overlap", (p = ion(); [p, p])),
        refused("must vanish at the conducting wall"; poloidal_flux = ones(7)),
        refused("nonnegative background"; background_charge_density = -1),
        refused("positive mass-solve tolerances"; rtol = 0),
        refused("permeability must be positive"; permeability = 0),
        refused("positive charge density at every", ion(; weight = 0)),
        refused("outside the imported solid toroidal", markers([(1.5, 0.0)], [(0, 0, 0)])),
    )
end

@testset "Only a published clock can start the next solid toroidal step" begin
    st = step!(plasma(), 1 / 32)
    st.time = 1 / 16
    @test_throws "clock changed" toroidal_solid_diagnostics(st)
    @test_throws "clock changed" step!(st, 1 / 64)
    @test st.step == 1
    st.time = 1 / 32
    step!(st, 1 / 64)
    @test H._tsl_checkpoint_snapshot(st).time == 3 / 64
end

@testset "The cumulative ion work bounds the initial kinetic energy" begin
    p = markers([(0.0, 0.0)], [(0, 0, 0)])
    st = ToroidalSolidHybridPIC(BOX, p; background_charge_density = 1)
    step!(step!(st, 1 / 32), 1 / 32)
    saved = H._tsl_checkpoint_snapshot(st)
    for shift in (-1, 1)
        # Ion work enters the reservoirs with opposite signs, leaving
        # every total and the final step unchanged.
        prior = merge(saved.prior_work, (; ion_work = Q(shift)))
        total = merge(saved.total_work, (; ion_work = Q(shift)))
        damaged = merge(saved, (; prior_work = prior, total_work = total))
        @test_throws "negative initial energy" H._tsl_restore!(st, damaged)
        st.prior_work, st.total_work = prior, total
        @test_throws "negative initial energy" report(st)
        @test_throws "negative initial energy" step!(st, 1 / 32)
        st.prior_work, st.total_work = deepcopy((saved.prior_work, saved.total_work))
    end
    @test st.step == 2
    @test H._tsl_restore!(st, saved) === st
end
