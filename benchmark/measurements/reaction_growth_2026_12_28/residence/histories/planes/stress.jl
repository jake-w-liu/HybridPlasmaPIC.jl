using HybridPlasmaPIC, Random, Serialization, Test
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
function check_run(T, shape, v)
    D = length(shape)
    g = FourierGrid(shape, ntuple(_ -> one(T), D))
    ps = map([(-1, 1), (1, 4)]) do (q, m)
        pop = ParticleSet{D,T}(2; q, m)
        pop.id .= (q < 0 ? 0 : 2) .+ (1:2)
        for d = 1:D
            pop.x[d] .= T[1/16, 13/16]
        end
        pop.weight .= T[1/8, 1/4]
        pop
    end
    C = prod(shape)
    cells = [(; inventory = 128 + j, velocity = v) for j = 1:C]
    supply = [(j % 5) / 8 for j = 1:C]
    exhaust = [(j % 7) / 8 for j = 1:C]
    st = init!(
        IonizingElectrostaticPIC(
            g,
            ps;
            neutral_cells = cells,
            neutral_cell_transport = :ballistic_periodic,
            neutral_cell_exhaust = exhaust,
            neutral_cell_supply = supply,
            cross_section = 2^20,
            E_iz = 0,
            rng = Xoshiro(91),
        ),
        ps,
    )
    keys =
        unique([ntuple(d -> iszero(v[d]) ? index[d] : 0, D) for index in CartesianIndices(shape)])
    for h in T[1/16, 1/32, 5/128, 1/8, 1/64, 3/32]
        step!(st, ps, h)
        data = electrostatic_diagnostics(st, ps).neutral_cell_stock
        supplied = data.supply.total.added_weight
        drained = data.exhaust.total.removed_weight
        reacted = data.total.debited_weight
        stock = data.remaining_weight
        for key in keys
            members = [
                j for (j, index) in enumerate(CartesianIndices(shape)) if
                all(d -> key[d] == 0 || key[d] == index[d], 1:D)
            ]
            supply_total = sum(j -> Q(cells[j].inventory) + supplied[j], members)
            @test sum(stock[members]) + sum(drained[members]) + sum(reacted[members]) ==
                  supply_total
        end
        state = H._checkpoint_state(st, ps)
        H._restore_checkpoint_state!(st, ps, state)
        @test isequal(H._checkpoint_state(st, ps), state)
        @test st.nextid == 5 + 2 * st.total.events
    end
    @test st.total.events > 0
end
@testset "Stationary line and plane totals with feed, removal, births and variable remaps" begin
    for T in (Float32, Float64)
        for v in ((0, 1, 0), (-1, 0, 0), (-1, 1 / 4, 0))
            check_run(T, (5, 3), v)
        end
        for v in (
            (1, 0, 0),
            (-1, 0, 1 / 4),
            (0, 1, 0),
            (0, -1, 1 / 4),
            (0, 0, 1 / 2),
            (1 / 8, 1, -1 / 4),
        )
            check_run(T, (4, 3, 2), v)
        end
    end
end
