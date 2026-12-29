using HybridPlasmaPIC, Test, Random, Serialization
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
const fixed = first(ARGS) == "fixed"
function regional(which, cell)
    g = FourierGrid((8, 2), (1.0, 1.0))
    rows = [1, 1, 1, 2, 1, 1, 4, 3, 1, 1, 1, 2, 1, 1, 4, 3]
    cells = [(inventory = w, velocity = (1, 0, 0)) for w in rows]
    feed = if which == :delayed
        [(times = (1, 2), rates = (0, 1)); fill(nothing, 15)]
    elseif which == :latest
        [(times = (1 / 8, 1 / 4), rates = (1, 1)); fill(nothing, 15)]
    elseif which == :otherfeed
        [j == 9 ? 4 : 0 for j = 1:16]
    elseif which == :active
        [j == 3 ? (times = (0, 3 / 8), rates = (1, 2)) : nothing for j = 1:16]
    else
        nothing
    end
    exhaust = which == :otherdrain ? [j == 9 ? 4 : 0 for j = 1:16] : nothing
    function fresh()
        species = map([(-1, 1), (1, 4)]) do (q, m)
            p = ParticleSet{2,Float64}(1; q, m)
            p.x[1][1] = (2cell - 1) / 16
            p.x[2][1] = 1 / 4
            p.weight[1] = 1 / 32
            p.id[1] = q < 0 ? 1 : 2
            return p
        end
        st = IonizingElectrostaticPIC(
            g,
            species;
            rng = Xoshiro(17),
            cross_section = 3 / 16,
            E_iz = 1 / 8,
            neutral_cells = cells,
            neutral_cell_transport = :ballistic_periodic,
            neutral_cell_supply = feed,
            neutral_cell_exhaust = exhaust,
        )
        init!(st, species)
        st, species
    end
    run = fresh()
    for dt in (1 / 16, 1 / 16, 1 / 8)
        step!(run..., dt)
    end
    @test iszero(first(run).total.events)
    key(r) = deepcopy((H._checkpoint_state(r...), electrostatic_diagnostics(r...)))
    snapshot = deepcopy(H._checkpoint_state(run...))
    @test which == :active ||
          snapshot.cell_transport_opening[1:8] == Q[11, 6, 4, 5, 6, 5, 7, 12] ./ 4
    copyrun = fresh()
    H._restore_checkpoint_state!(copyrun..., snapshot)
    @test isequal(key(copyrun), key(run))
    for r in (run, copyrun)
        step!(r..., 1 / 8)
    end
    @test isequal(key(copyrun), key(run))
    if which == :active
        @test any(w -> !isone(count_ones(denominator(w))), snapshot.cell_transport_opening)
        println("FORCED valid history with non-dyadic source accepted, cell=", cell)
        return
    end
    expected = Int(cell == 6)
    @test first(run).total.events == expected
    edit = deepcopy(snapshot)
    before, after = edit.cell_transport_opening, edit.cell_reservoir_phase.opening
    before[3], before[4] = before[4], before[3]
    after[4], after[5] = after[5], after[4]
    dst = fresh()
    original = key(dst)
    if fixed
        @test_throws "alternating" H._restore_checkpoint_state!(dst..., edit)
        @test isequal(key(dst), original)
    else
        H._restore_checkpoint_state!(dst..., edit)
        step!(dst..., 1 / 8)
        @test first(dst).total.events == 1 - expected
    end
    println(
        "REGIONAL ",
        (; which, cell, fixed, expected, observed = fixed ? nothing : first(dst).total.events),
    )
    flush(stdout)
end
@testset "Active or scheduled sources in disconnected regions" begin
    for which in (:delayed, :latest, :otherfeed, :otherdrain, :active), cell in (5, 6)
        regional(which, cell)
    end
end
