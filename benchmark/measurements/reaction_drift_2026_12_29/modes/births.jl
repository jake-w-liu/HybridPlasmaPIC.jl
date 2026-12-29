@assert VERSION >= v"1.13"
println((; VERSION, threads = Threads.nthreads()))
using HybridPlasmaPIC
using Random, Serialization, Test
@assert realpath(pkgdir(HybridPlasmaPIC)) == realpath(pwd())
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
const delayed = length(ARGS) == 2 && last(ARGS) == "delayed"
@assert length(ARGS) == 1 || delayed
const proposed = first(ARGS) == "fixed"
@assert proposed || first(ARGS) == "baseline"
# This predictor uses only the occupied cell's volume, the relative speed and the cross section.
# Cell volume = 1/8, relative speed = 1, represented area = 3/8. No prior field or reaction.
const area = 3 // 8
prob(w) = -expm1(-Float64(w * area))
function findseed(T)
    for seed = 1:10000
        rng = Xoshiro(seed)
        draws = ntuple(_ -> rand(rng, T), 4)
        if minimum(draws[1:3]) > prob(2) + 0.002 &&
           prob(1) + 0.004 < draws[4] < prob(5 // 4) - 0.004
            return seed, draws
        end
    end
    error("No seed")
end
function rowprofile(dir)
    x = Q[1, 1, 1, 2, 1, 1, 4, 3]
    y = Q[11, 6, 4, 5, 6, 5, 7, 12] ./ 4
    bad = y[[1, 2, 4, 3, 5, 6, 7, 8]]
    return dir > 0 ? (x, y, bad) : (reverse(x), reverse(y), reverse(bad))
end
function setup(T, moments, dir, target, seed, table)
    g = FourierGrid((8,), (one(T),))
    species = map([(-1, 1), (1, 4)]) do (q, m)
        ps = ParticleSet{1,T}(1; q, m)
        ps.x[1][1] = T((2target - 1) // 16)
        ps.weight[1] = T(1 // 32)
        ps.id[1] = q < 0 ? 1 : 2
        ps
    end
    velocity = (T(dir), zero(T), zero(T))
    weights = T.(first(rowprofile(dir)))
    config = if moments
        (;
            neutral_cell_baths = [
                (; inventory = w, velocity, thermal_energy = zero(T)) for w in weights
            ],
            neutral_cell_bath_transport = :ballistic_moments,
        )
    else
        (;
            neutral_cells = [(; inventory = w, velocity) for w in weights],
            neutral_cell_transport = :ballistic_periodic,
        )
    end
    # The table gives exactly 3/8 at E=1/2 by interpolation.
    law =
        table ?
        (
            energy = (T(1 // 4), T(3 // 4)),
            cross_section = (T(1 // 4), T(1 // 2)),
            above_table = :zero,
        ) : T(area)
    if delayed
        @assert !moments
        rates = [j == 1 ? (times = (1, 2), rates = (0, 1)) : nothing for j = 1:8]
        config = (; config..., neutral_cell_supply = rates)
    end
    st = IonizingElectrostaticPIC(
        g,
        species;
        cross_section = law,
        E_iz = T(1 // 8),
        rng = Xoshiro(seed),
        config...,
    )
    init!(st, species)
    return st, species
end
function signature(st, s)
    rng = r -> ntuple(i -> getfield(r, i), fieldcount(typeof(r)))
    return deepcopy((
        H._checkpoint_state(st, s),
        rng(st.rng),
        map(p -> (p.x, p.v, p.weight, p.id, p.tag), s),
        (st.inner.E, st.inner.ne),
        electrostatic_diagnostics(st, s),
    ))
end
function alter(saved, moments, dir, y, bad)
    edit = deepcopy(saved)
    if moments
        before, after = edit.cell_bath_transport_opening, edit.cell_bath_remaining
        parcel(w) = (mass = 5w, energy = 5w / 2, momentum = (5dir * w, Q(0), Q(0)))
        @test before == parcel.(y) && after == circshift(before, dir)
        before .= parcel.(bad)
    else
        before, after = edit.cell_transport_opening, edit.cell_reservoir_phase.opening
        @test before == y && after == circshift(before, dir)
        before .= bad
    end
    after .= deepcopy(circshift(before, dir))
    return edit
end
function totals(run)
    st, s = run
    return (st.total.events, st.nextid, length(s[1].id), length(s[2].id), st.total.neutral)
end
function experiment(T, moments, dir, which, table)
    x, y, bad = rowprofile(dir)
    seed, draws = findseed(T)
    target = dir == 1 ? which : 9 - which
    valid = circshift(y, 2dir)[target]
    changed = circshift(bad, 2dir)[target]
    predicted(w) = draws[4] < prob(w) ? (1, 5, 2, 2, Q(1 // 32)) : (0, 3, 1, 1, Q(0))
    @test predicted(valid) != predicted(changed)
    @test sum(x) == sum(y) == sum(bad)
    @test y == (x + 2circshift(x, dir) + circshift(x, 2dir)) / 4
    alternate(a) = sum(a[1:2:end]) - sum(a[2:2:end])
    @test alternate(x) == alternate(y) == 0 && abs(alternate(bad)) == 1 // 2
    fresh() = setup(T, moments, dir, target, seed, table)
    live = fresh()
    for dt in T[1/16, 1/16, 1/8]
        step!(live..., dt)
    end
    @test totals(live) == (0, 3, 1, 1, Q(0))
    if delayed
        supply = electrostatic_diagnostics(live...).neutral_cell_stock.supply
        @test all(iszero, supply.total.added_weight)
    end
    state = H._checkpoint_state(live...)
    edit = alter(state, moments, dir, y, bad)
    mktempdir() do root
        raw = joinpath(root, "genuine.raw")
        arc = joinpath(root, "genuine.archive")
        save_checkpoint(raw, live...)
        archive_run(arc, live...; rng_seed = seed)
        alt_raw = joinpath(root, "altered.raw")
        alt_arc = joinpath(root, "altered.archive")
        serialize(alt_raw, edit)
        H.save_run(alt_arc, edit, H.load_run(arc).meta)
        previous = signature(live...)
        step!(live..., T(1 / 8))
        @test totals(live) == predicted(valid)
        for (reader, okfile, badfile) in
            ((load_checkpoint!, raw, alt_raw), (load_archive!, arc, alt_arc))
            dest = fresh()
            beginning = signature(dest...)
            observed = nothing
            if proposed
                @test_throws "alternating" reader(dest..., badfile)
                @test isequal(beginning, signature(dest...))
            else
                reader(dest..., badfile)
                step!(dest..., T(1 / 8))
                @test totals(dest) == predicted(changed)
                observed = first(dest).total.events
            end
            reader(dest..., okfile)
            @test isequal(previous, signature(dest...))
            step!(dest..., T(1 / 8))
            @test isequal(signature(dest...), signature(live...))
            println(
                "BIRTH ",
                (;
                    T,
                    moments,
                    dir,
                    target,
                    table,
                    seed,
                    draws,
                    valid,
                    changed,
                    p = prob(valid),
                    pbad = prob(changed),
                    reader,
                    expected = first(live).total.events,
                    observed,
                ),
            )
            flush(stdout)
        end
    end
end
@testset "Opening mass, random selection and restoration" begin
    for T in (Float64, Float32),
        moments in (delayed ? (false,) : (false, true)),
        dir in (1, -1),
        which in (5, 6),
        table in (false, true)

        experiment(T, moments, dir, which, table)
    end
end
