include(joinpath(@__DIR__, "oracles.jl"))
function physics174(D, T, isphoto)
    counts = isphoto ? (0, 4) : (2, 4)
    n = isphoto ? (5, 2, 3)[1:D] : (5, 4, 3)[1:D]
    p = (isphoto ? (2, 3, 1) : (0, 1, 3))[D]
    shape = (NGP(), CIC(), TSC(), PCS())[p+1]
    pair = (
        rate = 20.0,
        capacity = 7,
        weight = 1 / 16,
        velocity = (0.25, -0.5, 0.125),
        seed = 0x0123456789abcdef,
        tag = 19,
    )
    photo = (
        hazard = 4,
        capacity = 13,
        weight = 1 / 16,
        photon_energy = 1.5,
        binding_energy = 1,
        seed = 0x423456789abcd201,
        tag = 22,
    )
    bath = (
        frequency = isphoto ? (2.25, 3.5) : (0.0, 3.5),
        temperature = 5 / 16,
        seed = 0xbadf00d4382eabf3,
    )
    kw = isphoto ? (; photoionization = photo) : (; pair_supply = pair)
    cfg = isphoto ? photo : pair
    make(c) = make174(
        D,
        T;
        counts = c,
        n,
        shape,
        kw...,
        background_charge = 0.125,
        velocity_bath = bath,
        source_order = :bath_then_birth,
    )
    println("independent oracle D=", D, " ", T, " photo=", isphoto, " shape=", shape)
    flush(stdout)
    st = make(counts)
    orig = snap174(st)
    @test orig.bath_opening === nothing && orig.bath_source.epoch == 0
    @test orig.schema == (isphoto ? 15 : 14)
    origin = maximum(vcat(orig.species[1].id, orig.species[2].id))
    slots =
        isphoto ? sort(collect(1:photo.capacity), by = i -> life174(photo.seed, i)) :
        collect(1:pair.capacity)
    if isphoto
        @test last.(orig.photo_source.lifetimes) == slots
        for (depth, slot) in orig.photo_source.lifetimes
            @test isapprox(depth, life174(photo.seed, slot); rtol = 4eps(Float64), atol = 0)
        end
    end
    h = 1 / 8
    tol = T === Float64 ? 2e-12 : 4e-6
    maxrho = maxE = maxdv = maxdx = maxwork = 0.0
    prior = 0
    for step = 1:5
        old = snap174(st)
        @test step!(st; dt = 0.0) === st
        @test isequal(old, snap174(st))
        x = [Float64.(matrix174(r.x)) for r in old.species]
        v = [Float64.(matrix174(r.v)) for r in old.species]
        rho0, G0 = solve174(old.species, n, p, x, 0.125)
        @test maximum(abs, rho0 .- old.fields.rho) < tol
        @test maximum(d -> maximum(abs, G0[d] .- old.fields.E[d]), 1:3) < tol
        for s = 1:2
            r = old.species[s]
            for i in eachindex(r.weight)
                v[s][:, i] .+= (Float64(r.q) * h / (2r.m)) .* force174(G0, x[s][:, i], n, p)
                x[s][:, i] .+= h .* v[s][1:D, i]
                if T === Float32
                    x[s][:, i] .+= [old.offsets[s][d][i] for d = 1:D]
                end
                x[s][:, i] .= mod.(x[s][:, i], collect(n))
            end
        end
        close = snap174(step!(st))
        endpoint = diag174(st)
        @test close.step == step && close.time == h * step
        rho, F = solve174(old.species, n, p, x, 0.125)
        maxrho = max(maxrho, maximum(abs, rho .- close.fields.rho))
        maxE = max(maxE, maximum(d -> maximum(abs, F[d] .- close.fields.E[d]), 1:3))
        @test maxrho < tol && maxE < tol
        @test abs(endpoint.projected_gauss_error) < tol
        @test abs(
            endpoint.integrated_grid_charge -
            (prod(n) / 8 + sum(r -> r.q * sum(r.weight), old.species)),
        ) < tol
        @test isapprox(
            Float64(endpoint.electric_energy),
            sum(a -> sum(abs2, a), F) / 2;
            atol = tol,
            rtol = tol,
        )
        countnow =
            isphoto ? count(i -> life174(photo.seed, i) <= h * step * photo.hazard, slots) :
            min(pair.capacity, floor(Int, pair.rate * h * step))
        b = countnow - prior
        phase = isphoto ? endpoint.photoionization : endpoint.pair_source
        @test phase.born == countnow &&
              phase.last_born == b &&
              phase.remaining == cfg.capacity - countnow &&
              phase.initial_max_id == origin
        pre = Matrix{Float64}[]
        post = Matrix{Float64}[]
        for s = 1:2
            r = close.species[s]
            k = length(old.species[s].id)
            vout = matrix174(r.v)
            @test length(r.id) == counts[s] + countnow
            @test r.id[1:k] == old.species[s].id &&
                  r.tag[1:k] == old.species[s].tag &&
                  r.weight[1:k] == old.species[s].weight
            active = bath.frequency[s] > 0
            u = matrix174(close.bath_opening[s])
            @test size(u, 2) == (active ? k + b : 0)
            push!(pre, active ? Float64.(u[:, 1:k]) : Float64.(vout[:, 1:k]))
            push!(post, Float64.(vout[:, 1:k]))
            for i = 1:k
                for d = 1:D
                    xgot = Float64(r.x[d][i]) + (T === Float32 ? close.offsets[s][d][i] : 0.0)
                    err = xgot - x[s][d, i]
                    maxdx = max(maxdx, abs(err - round(err / n[d]) * n[d]))
                end
                kick = Float64(r.q) * h / (2r.m) .* force174(F, x[s][:, i], n, p)
                for d = 1:3
                    vpre = v[s][d, i] + kick[d]
                    @test abs(pre[s][d, i] - vpre) < tol
                    expected =
                        (!active || iszero(r.weight[i])) ? vpre :
                        expected174(vpre, bath, s, i, step, d, Float64(r.m), h)
                    maxdv = max(maxdv, abs(expected - vout[d, i]))
                    (!active || iszero(r.weight[i])) && @test pre[s][d, i] == post[s][d, i]
                end
            end
            for j = 1:b
                i = k + j
                slot = slots[prior+j]
                pairid = origin + UInt64(2 * slot - 1)
                @test r.id[i] == pairid + UInt64(s - 1)
                @test r.tag[i] == cfg.tag && r.weight[i] == cfg.weight
                for d = 1:D
                    @test r.x[d][i] === coord174(cfg.seed, isphoto ? slot : pairid, d, T(n[d]))
                    T === Float32 && @test isequal(close.offsets[s][d][i], 0.0)
                end
                active && @test vout[:, i] == u[:, i]
                if isphoto
                    axis, sgn = direction174(photo.seed, slot)
                    intrinsic =
                        sqrt(big(2) * big(33) / 14 * (photo.photon_energy - photo.binding_energy)) /
                        r.m
                    recoil = vout[:, i]
                    @test count(!iszero, recoil) == 1 && sign(recoil[axis]) == sgn * (3 - 2s)
                    @test 0 <= intrinsic - abs(recoil[axis]) <= 4eps(T) * intrinsic
                else
                    @test Tuple(vout[:, i]) == pair.velocity
                end
            end
        end
        @test maxdx < tol && maxdv < tol
        K, M = tally174(pre, post, close.species)
        receipt = close.bath_source
        maxwork = max(maxwork, abs(Float64(K) - receipt.last_work))
        @test maxwork < 2e-13
        @test maximum(abs, Float64.(M) .- receipt.last_momentum) < 2e-13
        @test receipt.previous_work === old.bath_source.total_work &&
              receipt.previous_momentum === old.bath_source.total_momentum
        @test receipt.total_work === receipt.previous_work + receipt.last_work
        @test receipt.total_momentum === receipt.previous_momentum .+ receipt.last_momentum
        birth = [matrix174(r.v)[:, end-b+1:end] for r in close.species]
        units = map(r -> (; m = r.m, weight = fill(cfg.weight, b)), close.species)
        KE, P = tally174([zeros(3, b), zeros(3, b)], birth, units)
        @test KE == phase.last_transfer.kinetic_energy
        if isphoto
            @test P == phase.last_transfer.recoil_momentum_rounding
            @test phase.last_transfer.recoil_energy_rounding ==
                  b * Q174(photo.weight) * Q174(photo.photon_energy - photo.binding_energy) - KE >=
                  0
        else
            @test P == phase.last_transfer.momentum
        end
        if step == 2
            mktempdir(root174) do folder
                path = joinpath(folder, "state.raw")
                arc = joinpath(folder, "state.arc")
                save_checkpoint(path, st)
                archive_run(arc, st; rng_seed = 25)
                @test isequal(deserialize(path), close)
                expectednext = snap174(step!(st))
                for (reader, file) in ((load_checkpoint!, path), (load_archive!, arc))
                    dst = make((0, 0))
                    reader(dst, file)
                    @test isequal(snap174(dst), close)
                    @test isequal(snap174(step!(dst)), expectednext)
                end
                load_checkpoint!(st, path)
                @test isequal(snap174(st), close)
                for policy in (:velocity, :phase, :charge, :epoch)
                    bad = deepcopy(close)
                    if policy == :velocity
                        bad.bath_opening[2][1][1] += T(0.5)
                    elseif policy == :phase
                        if isphoto
                            bad.photo_source.lifetimes[1] = (
                                nextfloat(bad.photo_source.lifetimes[1][1]),
                                bad.photo_source.lifetimes[1][2],
                            )
                        else
                            bad = merge(
                                bad,
                                (; pair_source = merge(bad.pair_source, (; last_born = 0))),
                            )
                        end
                    elseif policy == :charge
                        bad.fields.rho[1] = nextfloat(bad.fields.rho[1])
                    else
                        bad = merge(
                            bad,
                            (; bath_source = merge(bad.bath_source, (; epoch = UInt64(2)))),
                        )
                    end
                    serialize(path, bad)
                    @test_throws ArgumentError load_checkpoint!(st, path)
                    @test isequal(snap174(st), close)
                end
            end
        end
        prior = countnow
    end
    println("oracle maxima ", (D, T, isphoto), " ", (; maxrho, maxE, maxdv, maxdx, maxwork))
    flush(stdout)
end
