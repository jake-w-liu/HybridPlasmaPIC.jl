using HybridPlasmaPIC, Random, Test
@assert realpath(pkgdir(HybridPlasmaPIC)) == realpath(pwd())
println("Julia ", VERSION, " ", pkgdir(HybridPlasmaPIC))
include(joinpath(pkgdir(HybridPlasmaPIC), "test/integrators/support/ionizing.jl"))
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
function reference(w, shift)
    # Distribute each translated donor to the surrounding grid cells.
    z = zeros(Q, size(w))
    D = ndims(w)
    for idx in CartesianIndices(w)
        pos = Tuple(idx) .+ shift
        for j in CartesianIndices(map(p -> floor(Int, p):ceil(Int, p), pos))
            a = prod(1 .- abs.(pos .- Tuple(j)))
            z[mod1.(Tuple(j), size(w))...] += w[idx] * a
        end
    end
    return z
end
function check_oracle(mode, T, tempdir)
    g = FourierGrid((4, 3, 4), T.((1, 1, 2)))
    v = T.((1 / 4, 0, -1 / 2))
    vq = Q.(v)
    dtlist = T.((1 / 16, 1 / 8, 1 / 32, 3 / 32, 1 / 4, 1 / 16, 1 / 8, 1 / 32))
    σ = T(1 / 4)
    weight = T(1 / 32)
    w = reshape(Q[1 + mod(13i, 19) // 16 for i = 1:prod(g.n)], g.n)
    # Only y=2 sees the primary. Plane 1 has a partial ramp and a drain.
    pulse = (times = (0, 3 / 8), rates = (1, 2))
    cell = CartesianIndex(1, 2, 1)
    drain = CartesianIndex(3, 1, 4)
    inlet = CartesianIndex(4, 1, 1)
    cells = [(inventory = T(m), velocity = v) for m in w]
    args = if mode == :moments
        (
            neutral_cell_baths = [(; c..., thermal_energy = 0) for c in cells],
            neutral_cell_bath_transport = :ballistic_moments,
        )
    elseif mode == :active
        (
            neutral_cells = cells,
            neutral_cell_transport = :ballistic_periodic,
            neutral_cell_supply = [
                i == inlet || i == cell ? pulse : nothing for i in CartesianIndices(w)
            ],
            neutral_cell_exhaust = [
                i == cell || i == drain ? 3 / 2 : 0 for i in CartesianIndices(w)
            ],
        )
    else
        (neutral_cells = cells, neutral_cell_transport = :ballistic_periodic)
    end
    build() = started(
        g,
        together(g, [(1 / 8, 1 / 2, 1 / 4)]; speed = 0, weight);
        args...,
        E_iz = 0,
        cross_section = σ,
        rng = Xoshiro(137),
    )
    live = build()
    runs = Any[live]
    rng = Xoshiro(137)
    elapsed = Q(0)
    count = 0
    maxerr = Q(0)
    qvolume = prod(Q.(g.L)) / prod(g.n)
    primitive(u) = (t = min(u, Q(3, 8)); t + Q(4, 3) * t * t)
    for (k, dt) in enumerate(dtlist)
        shifted = reference(w, vq .* Q(dt) .* g.n ./ Q.(g.L))
        @test sum(shifted) == sum(w)
        @test all(j -> sum(shifted[:, j, :]) == sum(w[:, j, :]), 1:3)
        w = shifted
        if mode == :active
            increment = primitive(elapsed + Q(dt)) - primitive(elapsed)
            for idx in (inlet, cell)
                w[idx] += increment
            end
        end
        elapsed += Q(dt)
        # Zero binding keeps the seed electron at rest and every newborn
        # comoving. Only this seed can draw each turn.
        p = -expm1(-BigFloat(w[cell] / qvolume * Q(σ) * Q(dt)) * sqrt(BigFloat(sum(abs2, vq))))
        u = rand(rng, T)
        @test abs(p - u) > 1e-5
        hit = u < p
        count += hit
        w[cell] -= hit * Q(weight)
        if mode == :active
            for idx in (cell, drain)
                w[idx] /= 1 + Q(3, 2) * Q(dt)
            end
        end
        for r in runs
            step!(r..., dt)
            st, ps = r
            @test st.last.events == hit && st.total.events == count && st.nextid == 3 + 2count
            @test rand(copy(st.rng), T) == rand(copy(rng), T)
            @test ps[1].x == ps[2].x && ps[1].v == ps[2].v && ps[1].weight == ps[2].weight
            @test sort(vcat(ps[1].id, ps[2].id)) == collect(1:2+2count)
            @test all(j -> Tuple(velocity(ps[1], j)) == vq, 2:count+1)
            @test st.total.kinetic_loss == st.total.binding == 0
            d = electrostatic_diagnostics(r...)
            @test d == electrostatic_diagnostics(live...)
            if mode == :moments
                c = d.neutral_cell_baths
                observed = getfield.(c.remaining, :weight)
                @test all(
                    x ->
                        x.thermal_energy == 0 &&
                            x.mass == 5x.weight &&
                            x.energy == x.mass * sum(abs2, vq) / 2 &&
                            x.momentum == x.mass .* vq,
                    c.remaining,
                )
                @test c.total.debit.mass == 5count * Q(weight)
            else
                c = d.neutral_cell_stock
                observed = c.remaining_weight
                @test c.total.neutral_debit.mass == 5count * Q(weight)
                if mode == :active
                    @test c.supply.total.added_weight[LinearIndices(g.n)[cell]] ==
                          primitive(elapsed)
                end
            end
            @test c.transport.before == c.transport.after
            difference = maximum(abs.(observed .- vec(w)))
            @test difference <= Q(1, big(2)^114)
            maxerr = max(maxerr, difference)
        end
        if k == 4
            for format in (:raw, :archive)
                path = joinpath(tempdir, string(mode, "-", T, "-", format))
                next = build()
                if format == :raw
                    save_checkpoint(path, live...)
                    load_checkpoint!(next..., path)
                else
                    archive_run(path, live...; rng_seed = 137)
                    load_archive!(next..., path)
                end
                @test electrostatic_diagnostics(next...) == electrostatic_diagnostics(live...)
                push!(runs, next)
            end
        else
            # The actual checkpoint validator is exercised after every step.
            H._checkpoint_state(live...)
        end
    end
    println((mode, T, count, maxerr = Float64(maxerr)))
    @test count > 0
    flush(stdout)
end
for T in (Float64, Float32), mode in (:active, :moments, :stock)
    @testset "independent 3d $T $mode" begin
        mktempdir(dir -> check_oracle(mode, T, dir))
    end
end
