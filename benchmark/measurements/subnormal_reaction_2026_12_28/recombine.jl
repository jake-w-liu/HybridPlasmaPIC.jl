include("setup.jl")
const Q = Rational{BigInt}
function series(kind, n, steps; seed = 110377)
    # One independent death process in each unit cell. Static longitudinal motion,
    # exact neutral charge in every cell, and resolved transverse kinetic energy.
    g = FourierGrid((n,), (Float64(n),))
    two = kind === :equal || kind === :mixed
    ne = two ? 2 : 1
    es = [ParticleSet{1,Float64}(n * (q < 0 ? ne : 2); q, m = q < 0 ? 1 : 4) for q in (-1, 1)]
    e, i = es
    e.id .= 1:ne*n
    i.id .= ne * n .+ (1:2n)
    we = kind === :mixed ? [0.75, 1.25] : two ? [1.0, 1.0] : [2.0]
    wi = kind === :mixed ? [0.5, 1.5] : [1.0, 1.0]
    for j = 1:n
        for k = 1:ne
            p = ne * (j - 1) + k
            e.x[1][p] = j - 0.5
            e.v[2][p] = two && k == 2 ? -1.5 : 1.25
            e.weight[p] = we[k]
        end
        for k = 1:2
            p = 2 * (j - 1) + k
            i.x[1][p] = j - 0.5
            i.v[3][p] = k == 1 ? 0.25 : -0.75
            i.weight[p] = wi[k]
        end
    end
    common = kind === :equal
    rec =
        common ? (rate = 1, weight = 1, rng = Xoshiro(seed)) :
        (rate = 1, policy = :unequal_weight, rng = Xoshiro(seed))
    st = init!(
        IonizingElectrostaticPIC(
            g,
            es;
            neutral_inventory = 0,
            cross_section = 0,
            E_iz = 0.25,
            rng = Xoshiro(91),
            recombination = rec,
        ),
        es,
    )
    h = 0.5 / steps
    stats = @timed for j = 1:steps
        step!(st, es, h)
    end
    d = electrostatic_diagnostics(st, es)
    r = d.recombination.total
    @test all(iszero, st.inner.E)
    @test sum(e.weight) == sum(i.weight) == 2 * n - r.neutral
    @test iszero(r.field_work)
    @test r.removed_kinetic + r.binding_release == r.neutral_energy + r.radiation
    @test r.radiation >= r.binding_release == r.neutral / 4
    @test length(Set([e.id; i.id])) == nparticles(e) + nparticles(i)
    # Check independent exact per-encounter radiation and product momentum using
    # the analytic relative kinetic energy lost, 1/2 times 4/5 times |v_e-v_i|^2.
    mY, mZ, rad, atom = Q(0), Q(0), Q(0), Q(0)
    for ev in st.recombination.events
        ey, iz = Q(ev.electron_velocity[2]), Q(ev.ion_velocity[3])
        w = common ? Q(1) : Q(ev.debit)
        mY += w * ey
        mZ += w * 4 * iz
        rad += w * (Q(1 // 4) + Q(2 // 5) * (ey^2 + iz^2))
        atom += w * (ey^2 + 16 * iz^2) / 10
    end
    @test r.neutral_momentum == (0, mY, mZ)
    @test r.radiation == rad
    @test r.neutral_energy == atom
    if kind === :mixed
        primaries = filter(x -> isodd(x.ids[1]), st.recombination.events)
        hits = length(primaries)
        heavy = count(x -> iseven(x.ids[2]), primaries)
        p = -expm1(-2.25h)
        z0 = (hits - n * p) / sqrt(n * p * (1 - p))
        z1 = (heavy - hits * 2 / 3) / sqrt(hits * 2 / 9)
        @test max(abs(z0), abs(z1)) < 4.5
        println((;
            kind,
            n,
            steps,
            seed,
            hits,
            heavy,
            z_accept = z0,
            z_partner = z1,
            bytes = stats.bytes,
            seconds = stats.time,
        ))
        return
    end
    stock = zeros(Int, n)
    for p in eachindex(e.weight)
        stock[ceil(Int, e.x[1][p])] += Int(e.weight[p])
    end
    # For remaining charge state 2, the first loss has rate 4. At state 1
    # the loss rate is 1. One split step can remove the second pair in the
    # common mode but the heavy-electron mode can remove at most one ion.
    p2 = exp(-2.0)
    p1_exact = 4 / 3 * (exp(-0.5) - p2)
    p20 = common ? (1 - exp(-2h)) * (1 - exp(-h)) : 0.0
    p21 = 1 - exp(-4h) - p20
    p1_split = p21 * (exp(-0.5) - p2) / (exp(-h) - exp(-4h))
    p1 = count(==(1), stock) / n
    p2obs = count(==(2), stock) / n
    z1 = (p1 - p1_split) / sqrt(p1_split * (1 - p1_split) / n)
    z2 = (p2obs - p2) / sqrt(p2 * (1 - p2) / n)
    @test max(abs(z1), abs(z2)) < 4.5
    println((;
        kind,
        n,
        steps,
        h,
        seed,
        p1,
        p1_split,
        p1_exact,
        p2obs,
        p2,
        z1,
        z2,
        bias = p1_split - p1_exact,
        bytes = stats.bytes,
        seconds = stats.time,
    ))
    flush(stdout)
    return p1_split - p1_exact, p1 - p1_exact
end
function closed_form(kind, dt)
    q = exp(-dt)
    denominator = 3 * (1 + q + q^2)
    relative =
        kind === :equal ? -(1 - q)^2 / denominator : (1 - q) * (3 + 2q + q^2) / (q * denominator)
    return (exp(-0.5) - exp(-2.0)) * relative
end
@testset "Two-pair exact bias identities and sampled transitions" begin
    for kind in (:equal, :partial)
        for k in (1, 2, 4, 8)
            bias, observed = series(kind, 8192, k)
            reference = closed_form(kind, 0.5 / k)
            @test abs(reference - bias) < 4e-15
            println((; kind, k, identity_error = bias - reference))
        end
    end
    series(:mixed, 8192, 1)
end
