# Use the direct periodic DFT and real-space spline images from the
# Cartesian tests. The independent state here advances u, drift uses v.
function proper_rows(n, L, T, k)
    rows = [sample(n, L, i, i == 3 ? 0 : k) for i = 1:3]
    for r in rows
        r.v[1] .+= T(3 / 8)
        r.v[2] .-= T(1 / 4)
        r.v[3] .+= T(1 / 2)
    end
    k > 0 && (rows[1].x[1][1] = L[1] - T(1 / 1024))
    return rows
end

function proper_orbit(n, T, shape)
    L = map(m -> T(m / 2), n)
    rows = proper_rows(n, L, T, 5)
    c = one(T)
    st = init!(
        cuda_electrostatic_stepper(
            n,
            L,
            map(resident, rows);
            dt = DT,
            shape,
            charge_sum = :signed_bins,
            relativistic_c = c,
            background_charge = 1 / 4,
        ),
    )
    first_state = snapshot(st)
    @test first_state.schema == 5 && first_state.phase === :synchronized_proper_integer
    @test first_state.previous === nothing
    @test isempty(last(first_state.proper)[1])
    ref = proper_rows(n, Float64.(L), Float64, 5)
    for (r, u) in zip(ref, first_state.proper), p in eachindex(r.weight)
        gamma = inv(sqrt(1 - sum(a -> a[p]^2, r.v)))
        for d = 1:3
            r.v[d][p] *= gamma
            @test abs(u[d][p] - r.v[d][p]) <= 8eps(T)
        end
    end
    f = reference(ref, n, Float64.(L), shape, 1 / 4)
    for step = 1:2
        kick!(ref, f)
        for r in ref, p in eachindex(r.weight)
            gamma = sqrt(1 + sum(a -> a[p]^2, r.v))
            for d in eachindex(n)
                r.x[d][p] = mod(r.x[d][p] + DT * r.v[d][p] / gamma, L[d])
            end
        end
        f = reference(ref, n, Float64.(L), shape, 1 / 4)
        kick!(ref, f)
        step!(st)
        s = snapshot(st)
        @test s.step == step && s.time == T(step * DT)
        @test s.species[1].x[1][1] < DT
        @test maximum(abs, s.fields.rho - f.charge) <= 64eps(T)
        @test all(d -> maximum(abs, s.fields.E[d] - f.E[d]) <= 64eps(T), 1:3)
        for (r, row, u) in zip(ref, s.species, s.proper), p in eachindex(r.weight)
            gamma = sqrt(1 + sum(a -> a[p]^2, r.v))
            @test all(d -> abs(u[d][p] - r.v[d][p]) <= 32eps(T), 1:3)
            @test all(d -> abs(row.v[d][p] - r.v[d][p] / gamma) <= 32eps(T), 1:3)
            @test sum(a -> Float64(a[p])^2, row.v) < 1
            @test all(d -> abs(row.x[d][p] - r.x[d][p]) <= 16eps(T), eachindex(n))
        end
    end
    s = snapshot(st)
    d = cuda_electrostatic_host_diagnostics(st)
    @test d.projected_gauss_error <= 64eps(T)
    exact = setprecision(BigFloat, 256) do
        kinetic = zero(BigFloat)
        for (r, u) in zip(s.species, s.proper), p in eachindex(r.weight)
            kinetic += BigFloat(r.weight[p]) * r.m * (sqrt(1 + sum(a -> BigFloat(a[p])^2, u)) - 1)
        end
        kinetic
    end
    lo, hi = d.kinetic_energy_bounds
    @test lo <= exact <= hi
    @test hi - lo <= 16eps(T)^2 * d.kinetic_energy
    @test d.total_energy_bounds == (lo + d.electric_energy, hi + d.electric_energy)
    @test d.total_energy == d.kinetic_energy + d.electric_energy
    Q = Rational{BigInt}
    for j = 1:3
        @test d.particle_momentum[j] == sum(
            Q(r.m) * Q(r.weight[p]) * Q(u[j][p]) for (r, u) in zip(s.species, s.proper) for
            p in eachindex(r.weight)
        )
    end
end

@testset "Proper velocity with signed charge $n $shape $T" for T in (Float32, Float64),
    n in ((5,), (5, 4), (5, 3, 2)),
    shape in (NGP(), CIC(), TSC(), PCS())

    proper_orbit(n, T, shape)
end

function proper_recovery(T, n)
    L = T.(n)
    build(k) = cuda_electrostatic_stepper(
        n,
        L,
        map(resident, proper_rows(n, L, T, k));
        dt = DT,
        charge_sum = :signed_bins,
        relativistic_c = 1,
        shape = TSC(),
    )
    st = init!(build(5))
    other = build(0)
    mktempdir() do dir
        raw, arc = joinpath(dir, "raw"), joinpath(dir, "arc")
        for step = 0:2
            saved = snapshot(st)
            @test step!(st; dt = 0) === st && isequal(snapshot(st), saved)
            @test_throws ArgumentError step!(st; dt = 2DT)
            save_checkpoint(raw, st)
            archive_run(arc, st; rng_seed = 491)
            step!(st)
            accepted = snapshot(st)
            for (loader, path) in ((load_checkpoint!, raw), (load_archive!, arc))
                @test loader(other, path) === other
                @test isequal(snapshot(other), saved)
                step!(other)
                @test isequal(snapshot(other), accepted)
            end
            function reject(bad)
                serialize(raw, bad)
                @test_throws ArgumentError load_checkpoint!(st, raw)
                @test isequal(snapshot(st), accepted)
            end
            reject(merge(saved, (; phase = :synchronized_integer)))
            reject(merge(saved, (; schema = 3)))
            reject(
                merge(
                    saved,
                    (; configuration = merge(saved.configuration, (; relativistic_c = T(2)))),
                ),
            )
            bad = deepcopy(saved)
            bad.proper[1][1][1] += T(1 / 8)
            reject(bad)
            bad = deepcopy(saved)
            bad.species[1].v[2][1] = nextfloat(bad.species[1].v[2][1])
            reject(bad)
            bad = deepcopy(saved)
            bad.proper[1] = bad.species[1].v
            reject(bad)
            if step == 0
                reject(merge(saved, (; previous = accepted.previous)))
                continue
            end
            reject(merge(saved, (; previous = nothing)))
            bad = deepcopy(saved)
            bad.previous[1].u[3][1] += T(1 / 8)
            reject(bad)
            bad = deepcopy(saved)
            bad.previous[1].x[1][1] = L[1]
            reject(bad)
            bad = deepcopy(saved)
            bad.previous[1].x[1][1] = T(1 / 2)
            reject(bad)
            bad = deepcopy(saved)
            bad.previous[1] = merge(bad.previous[1], (; u = bad.proper[1]))
            reject(bad)
            if T === Float32
                bad = deepcopy(saved)
                bad.previous[1].tail[1][1] = 1e-4
                reject(bad)
                bad = deepcopy(saved)
                bad.offsets[1][1][2] += 2.0^-42
                reject(bad)
            end
        end
        s = snapshot(st)
        z = copy(st.fields.E[1])
        fill!(st.fields.E[1], T(1e18))
        @test_throws ArgumentError step!(st)
        copyto!(st.fields.E[1], z)
        @test isequal(snapshot(st), s)
        save_checkpoint(raw, st)
        bytes = read(raw)
        copyto!(st.motion[1].previous.u[1], fill(T(1 / 2), 5))
        @test_throws ArgumentError save_checkpoint(raw, st)
        @test read(raw) == bytes
        @test load_checkpoint!(st, raw) === st
        @test isequal(snapshot(st), s)
        step!(st)
        @test st.step == 4
        @test init!(st) === st && snapshot(st).previous === nothing
    end
end

@testset "Proper velocity replay, restart and rollback $n $T" for T in (Float32, Float64),
    n in ((7,), (5, 4), (5, 3, 2))

    proper_recovery(T, n)
end

@testset "Cartesian relativistic admission $T" for T in (Float32, Float64)
    n = (5, 3)
    L = T.(n)
    r = ParticleSet{2,T}(1; q = 0)
    buildrow(c; bath = nothing) = cuda_electrostatic_stepper(
        n,
        L,
        resident(r);
        dt = DT,
        charge_sum = :signed_bins,
        relativistic_c = c,
        velocity_bath = bath,
    )
    for c in (-1, 0, NaN, Inf, true, 1 // big(10)^500)
        @test_throws ArgumentError buildrow(c)
    end
    @test_throws ArgumentError buildrow(1; bath = (frequency = 1, temperature = 1, seed = 1))
    r.v[1][1] = one(T)
    @test_throws ArgumentError buildrow(1)
    r.v[1][1] = T(3 / 4)
    r.v[2][1] = T(-3 / 4)
    @test_throws ArgumentError buildrow(1)
    r.v[2][1] = zero(T)
    r.v[1][1] = T(1 / 2)
    r.v[3][1] = T(-1 / 4)
    st = init!(buildrow(1))
    start = snapshot(st)
    for _ = 1:4
        step!(st)
    end
    final = snapshot(st)
    @test isequal(final.proper, start.proper)
    @test isequal(final.species[1].v, start.species[1].v)
    @test final.species[1].x[1][1] ≈ T(1 / 32)
    @test iszero(final.fields.rho)
    @test cuda_electrostatic_host_diagnostics(st).kinetic_energy > 0
    r.weight[1] = zero(T)
    @test iszero(cuda_electrostatic_host_diagnostics(init!(buildrow(1))).kinetic_energy)
end
