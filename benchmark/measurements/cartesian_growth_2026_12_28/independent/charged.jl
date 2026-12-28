# Exercise unequal prefixes and after-growth drift. Compare the new branch
# with the shared signed-bin solver and independently sum the cardinal
# splines by distances to all periodic images.
bspline(::NGP, d) = -0.5 <= d < 0.5 ? 1.0 : 0.0
bspline(::CIC, d) = max(1.0 - abs(d), 0.0)
bspline(::TSC, d) = abs(d) <= 0.5 ? 0.75 - d^2 : max(1.5 - abs(d), 0.0)^2 / 2
bspline(::PCS, d) = abs(d) <= 1 ? 2 / 3 - d^2 + abs(d)^3 / 2 : max(2 - abs(d), 0.0)^3 / 6
function deposit(s, shape)
    n = s.configuration.n
    out = fill(Float64(s.configuration.background_charge), n)
    for ps in s.species, i in eachindex(ps.id), I in CartesianIndices(n)
        z = prod(eachindex(n)) do d
            x = Float64(ps.x[d][i]) - (I[d] - 1)
            sum(m -> bspline(shape, x + m * n[d]), -1:1)
        end
        out[I] += z * Float64(ps.q) * Float64(ps.weight[i])
    end
    return out
end
function trajectories(n, T, shape, kind)
    cap = 5
    photo = kind == :photo
    setting =
        photo ? (; photoionization = (; photolaw..., hazard = 10, capacity = cap)) :
        (; pair_supply = (; pairlaw..., rate = 24, capacity = cap))
    counts = (2, 1)
    bg = T(1 / 32)
    grid = () -> seed_rows(n, T; counts)
    st = init!(setup(n, T, shape; rows = grid(), background_charge = bg, setting...))
    control = init!(setup(n, T, shape; rows = grid(), background_charge = bg))
    @test isequal(snapshot(st).fields, snapshot(control).fields)
    maxrho = 0.0
    for j = 1:5
        before = st.pair_supply.born
        s = snapshot(step!(st))
        if j == 1
            other = snapshot(step!(control))
            @test isequal(s.fields, other.fields)
            for i = 1:2
                @test all(
                    d -> s.species[i].x[d][1:counts[i]] == other.species[i].x[d],
                    eachindex(n),
                )
                @test all(d -> s.species[i].v[d][1:counts[i]] == other.species[i].v[d], 1:3)
            end
        end
        oracle = deposit(s, shape)
        maxrho = max(maxrho, maximum(abs, oracle .- s.fields.rho))
        @test maximum(abs, oracle .- s.fields.rho) <= 6eps(T)
        @test all(
            i -> length(s.species[i].id) == counts[i] + before + st.pair_supply.last_born,
            1:2,
        )
        @test allunique(vcat(map(p -> p.id, s.species)...))
        @test exact_energy(s.species)[1] == diagnose(st).kinetic_energy
    end
    println((; n, T, shape, kind, maxrho))
    return st
end
@testset "Original charged rows, signed deposition and unequal prefixes" begin
    for (n, T, shape) in (
            ((4, 3, 2), Float32, PCS()),
            ((4, 5), Float32, CIC()),
            ((5,), Float64, TSC()),
            ((5, 3), Float64, NGP()),
        ),
        kind in (:pair, :photo)

        trajectories(n, T, shape, kind)
    end
end
flush(stdout)
