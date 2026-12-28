include("begin.jl")
function compound_check(T)
    n = 65536
    g = FourierGrid((64,), (T(1),))
    ps = pair(g, n; weight = T(1 / n), speed = 0, charge = false)
    ps[1].v[2] .= 1
    h = T(0.01)
    gas = (nσ = 100, mass = 4, velocity = (0, 0, 0), rng = Xoshiro(42))
    st = IonizingElectrostaticPIC(
        g,
        ps;
        neutral_inventory = 4,
        cross_section = 25,
        E_iz = T(0.33),
        elastic_neutral = gas,
        rng = Xoshiro(127),
    )
    init!(st, ps)
    step!(st, ps, h)
    d = electrostatic_diagnostics(st, ps)
    exchange = d.neutral_elastic.last
    C, R = 0.2, 0.8
    alpha = 100 * Float64(h)
    scatter = -expm1(-alpha)
    low = sqrt(2Float64(st.E_iz))
    anti(s) = s^2 / 2 + exp(-alpha * s) * (s / alpha + 1 / alpha^2)
    conditional(s) = (anti(1) - anti(s)) / (2C * R)
    probability = (1 - scatter) * scatter + scatter * conditional(low)
    test_birth(x) = abs(x - probability) / sqrt(probability * (1 - probability) / n)
    controls = (
        omit = scatter,
        force = conditional(low),
        skip = conditional(0.6),
        speed = (1 - scatter) * scatter + scatter^2 * (1 - low^2) / (4C * R),
    )
    function elastic_test(actual, mean, sd)
        expected = scatter * mean
        err = sqrt((scatter * (sd^2 + mean^2) - expected^2) / n)
        abs(Float64(actual) - expected) / err
    end
    score = (
        birth = test_birth(d.last_ionization.events / n),
        energy = elastic_test(exchange.bath_energy, C * R, C * R / sqrt(3)),
        px = elastic_test(exchange.bath_momentum[1], 0, R / sqrt(3)),
        py = elastic_test(exchange.bath_momentum[2], R, R / sqrt(3)),
        pz = elastic_test(exchange.bath_momentum[3], 0, R / sqrt(3)),
    )
    @show T probability d.last_ionization.events score map(test_birth, controls)
    @test maximum(values(score)) < 5
    @test minimum(values(map(test_birth, controls))) > 5
    r = d.last_ionization
    @test abs(r.kinetic_loss - r.binding) < 64eps(T)
    @test iszero(sum(abs2, st.inner.ne)) && all(iszero, st.inner.E)
    @test d.neutral_remaining == 4 - Q(r.events) / n
    @test d.nextid == 2n + 2r.events + 1
    @test all(ps[1].id[n+1:end] .== (2n .+ (1:2:2r.events)))
    @test all(ps[2].id[n+1:end] .== (2n .+ (2:2:2r.events)))
    step!(st, ps, h / 2)
    @show maximum(abs, st.inner.E[1])
    @test maximum(abs, st.inner.E[1]) > 0
    envcheck()
end
function paired_snapshot(st, ps)
    record = H._checkpoint_state(st, ps)
    return merge(record, (last_birth = H._paired_empic_report_values(record.last_birth),))
end
function pair_check(T, namespace)
    g = FourierGrid((5, 3), (T(1.25), T(0.75)))
    function beginpair()
        ps = pair(g, 0)
        st = PairedEMPICStepper(
            g,
            ps;
            pair_rate = 64,
            pair_capacity = 12,
            pair_weight = T(1 / 16),
            velocity = (T(0.125), T(-0.25), T(0.5)),
            seed = 72,
            n_sub = 2,
            birth_limit = 3,
            c = 1,
            shape = PCS(),
            id_namespace = namespace,
        )
        init!(st)
        return st, ps
    end
    st, ps = beginpair()
    snapshot = deepcopy(paired_snapshot(st, ps))
    @test_throws "per-step birth limit" step!(st, T(1 / 8))
    step!(st, zero(T))
    @test isequal(snapshot, paired_snapshot(st, ps))
    for h in T.([1 / 64, 1 / 32, 3 / 64, 1 / 64, 1 / 128, 1 / 64, 1 / 32, 1 / 32, 1 / 32, 1 / 64])
        step!(st, h)
        due = min(12, Int(floor(64Q(st.inner.time[]))))
        @test st.born == due
        @test all(
            iszero,
            (st.inner.E..., st.inner.B..., st.inner.J..., st.inner.rho_n, st.inner.rho_np1),
        )
        @test ps[1].x == ps[2].x && ps[1].v == ps[2].v
        @test all(c -> all(==(st.velocity[c]), ps[1].v[c]), 1:3)
        for j = 1:2
            expected = namespace === :shared ? collect(j:2:(2due)) : collect(1:due)
            @test ps[j].id == expected
        end
        d = electromagnetic_diagnostics(st).source
        @test d.transfer.weight_per_species == due // 16
        @test d.transfer.kinetic_energy == due * Q(5 // 16) * sum(abs2, map(Q, st.velocity)) / 2
    end
    @test st.born == 12
    path = joinpath(TMP, "paired-$namespace-$T")
    save_checkpoint(path * ".bin", st)
    archive_run(path * ".arc", st; rng_seed = 72)
    step!(st, T(1 / 64))
    for (loader, ext) in ((load_checkpoint!, ".bin"), (load_archive!, ".arc"))
        d, row = beginpair()
        loader(d, path * ext)
        step!(d, T(1 / 64))
        @test isequal(paired_snapshot(st, ps), paired_snapshot(d, row))
    end
    @show T namespace st.born
    envcheck()
end
@testset "Charged mixed threshold controls" begin
    for T in (Float32, Float64)
        @time compound_check(T)
    end
end
@testset "Paired nonzero supply at exact current cancellation" begin
    @time pair_check(Float32, :shared)
    @time pair_check(Float64, :per_species)
end
