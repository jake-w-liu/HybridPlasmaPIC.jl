module SlabGyroMirrorThermalPairTests
using HybridPlasmaPIC, Random, Test
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

# Independent BigFloat geometry of the documented periodic guides:
# u = a*sin(kz), v = ay*cos(kz), |B| = B0*sqrt(1+u²+v²) and the torsion
# b⋅curl(b) = (v*u' - u*v')/W² = a*ay*k/W² (zero for the planar guide).
function oracle_field(a, ay, z, Lz, B0)
    a, ay = BigFloat(a), BigFloat(ay)
    k = 2 * BigFloat(π) / BigFloat(Lz)
    u, v = a * sin(k * BigFloat(z)), ay * cos(k * BigFloat(z))
    W2 = 1 + u^2 + v^2
    return (B = BigFloat(B0) * sqrt(W2), torsion = a * ay * k / W2)
end

const LZ = 4
vector_mirror(::Type{T}, a) where {T} = H._SlabGyroVectorMirror(
    T(a),
    T(a),
    H._exact_rational(2π) / H._exact_rational(T(LZ)),
    [H._SlabGyroVectorMirrorRing{T}[]],
)
planar_mirror(::Type{T}, a) where {T} = H._SlabGyroMirror(
    T(a),
    H._exact_rational(2π) / H._exact_rational(T(LZ)),
    [H._SlabGyroMirrorRing{T}[]],
)
local_field(mirror, z::T) where {T} = H._sg_mirror_field(mirror, z, T(LZ), one(T))

# One relaxation row; returns stored velocities, moments and exact receipts.
function row(::Type{T}, case, rng) where {T}
    jacobian = if case.vector
        (Q(case.m) / Q(case.q), case.field_a, Q(case.m) / Q(case.q), case.field_b)
    else
        nothing
    end
    return H._sg_weighted_pair_row(
        T,
        T(case.va),
        T(case.vb),
        T(case.mua),
        T(case.mub),
        Q(case.wa) * Q(case.m),
        Q(case.wb) * Q(case.m),
        Q(case.wa) * case.field_a.B,
        Q(case.wb) * case.field_b.B,
        rng;
        jacobian,
    )
end

function make_case(::Type{T}; vector, za, zb, va, vb, mua, mub, wa, wb, m, q) where {T}
    mirror = vector ? vector_mirror(T, 1 // 2) : planar_mirror(T, 1 // 2)
    field_a, field_b = local_field(mirror, T(za)), local_field(mirror, T(zb))
    oracle_a = oracle_field(T(1 // 2), vector ? T(1 // 2) : zero(T), T(za), LZ, 1)
    oracle_b = oracle_field(T(1 // 2), vector ? T(1 // 2) : zero(T), T(zb), LZ, 1)
    return (; vector, za, zb, va, vb, mua, mub, wa, wb, m, q, field_a, field_b, oracle_a, oracle_b)
end

@testset "Local mirror magnitude and torsion against an independent evaluation" begin
    for T in (Float32, Float64), z in (0.0, 0.3, 1.7, 2.5, 3.9)
        vector = local_field(vector_mirror(T, 1 // 2), T(z))
        oracle = oracle_field(T(1 // 2), T(1 // 2), T(z), LZ, 1)
        @test abs(BigFloat(vector.B) - oracle.B) <= 8eps(Float64) * oracle.B
        @test abs(BigFloat(vector.torsion) - oracle.torsion) <= 64eps(Float64) * oracle.torsion
        planar = local_field(planar_mirror(T, 1 // 2), T(z))
        flat = oracle_field(T(1 // 2), zero(T), T(z), LZ, 1)
        @test abs(BigFloat(planar.B) - flat.B) <= 8eps(Float64) * flat.B
    end
end

@testset "B*par Jacobian law of the relative parallel deviation" begin
    T = Float64
    # m/q = 4 and macro masses (1, 3) give |c|*D/B ≈ 0.3–0.4 on both factors.
    case = make_case(
        T;
        vector = true,
        za = 0.3,
        zb = 1.7,
        va = 3 // 8,
        vb = 0,
        mua = 1 // 32,
        mub = 1 // 32,
        wa = 1 // 4,
        wb = 3 // 4,
        m = 4,
        q = 1,
    )
    Ma, Mb = BigFloat(case.wa * case.m), BigFloat(case.wb * case.m)
    Mt = Ma + Mb
    λ = Ma * Mb / Mt
    Ba, Bb = case.oracle_a.B, case.oracle_b.B
    ca, cb = (case.m / case.q) * case.oracle_a.torsion, (case.m / case.q) * case.oracle_b.torsion
    va, vb = BigFloat(case.va), BigFloat(case.vb)
    u = (Ma * va + Mb * vb) / Mt
    Hrel =
        λ * (va - vb)^2 / 2 +
        BigFloat(case.wa) * Ba * BigFloat(case.mua) +
        BigFloat(case.wb) * Bb * BigFloat(case.mub)
    D = sqrt(2Hrel / λ)
    αa, βa = Ba + ca * u, ca * Mb * D / Mt
    αb, βb = Bb + cb * u, -cb * Ma * D / Mt
    # The whole interval is admissible, so the density is (1-x²)J(x) on [-1, 1].
    @test αa > abs(βa) && αb > abs(βb)
    @test abs(βa) / αa > 1 // 4
    A, B, C = αa * αb, αa * βb + βa * αb, βa * βb
    Z = 4A / 3 + 4C / 15
    m1, m2, m3, m4 = (4B / 15) / Z, (4A / 15 + 4C / 35) / Z, (4B / 35) / Z, (4A / 35 + 4C / 63) / Z
    @test m3 > 0

    function moments(case, D, N, seed)
        rng = Xoshiro(seed)
        s1 = s2 = zero(BigFloat)
        for _ = 1:N
            a, b = row(T, case, rng)[1:2]
            x = (BigFloat(a) - BigFloat(b)) / D
            s1 += x
            s2 += x^2
        end
        return s1 / N, s2 / N
    end

    N = 40_000
    x1, x2 = moments(case, D, N, 20261204)
    @test abs(x1 - m1) <= 5sqrt((m2 - m1^2) / N)
    @test abs(x2 - m2) <= 5sqrt((m4 - m2^2) / N)
    # The flat law has zero mean; the Jacobian bias is resolved at > 10 sigma.
    @test abs(m1) > 10sqrt((m2 - m1^2) / N)

    # The planar guide has B*par = |B|, so the same pair follows the flat law
    # (1-x²): E[x] = 0 and E[x²] = 1/5, the H/5 relative parallel share.
    flat = make_case(
        T;
        vector = false,
        za = 0.3,
        zb = 1.7,
        va = 3 // 8,
        vb = 0,
        mua = 1 // 32,
        mub = 1 // 32,
        wa = 1 // 4,
        wb = 3 // 4,
        m = 4,
        q = 1,
    )
    Ba, Bb = flat.oracle_a.B, flat.oracle_b.B
    Hflat =
        λ * (va - vb)^2 / 2 +
        BigFloat(flat.wa) * Ba * BigFloat(flat.mua) +
        BigFloat(flat.wb) * Bb * BigFloat(flat.mub)
    Dflat = sqrt(2Hflat / λ)
    N = 20_000
    y1, y2 = moments(flat, Dflat, N, 77)
    @test abs(y1) <= 5sqrt(BigFloat(1) / 5 / N)
    @test abs(y2 - BigFloat(1) / 5) <= 5sqrt((BigFloat(3) / 35 - BigFloat(1) / 25) / N)
end

@testset "Exact per-row invariants and admitted B*par" begin
    for T in (Float32, Float64)
        cases = (
            make_case(
                T;
                vector = true,
                za = 0.3,
                zb = 1.7,
                va = 3 // 8,
                vb = 0,
                mua = 1 // 32,
                mub = 1 // 32,
                wa = 1 // 4,
                wb = 3 // 4,
                m = 4,
                q = 1,
            ),
            # Negative charge reverses the torsion term; equal weights.
            make_case(
                T;
                vector = true,
                za = 2.5,
                zb = 2.5,
                va = -1 // 4,
                vb = 1 // 2,
                mua = 0,
                mub = 1 // 16,
                wa = 1,
                wb = 1,
                m = 1,
                q = -1,
            ),
            # Large weight ratio.
            make_case(
                T;
                vector = true,
                za = 0.9,
                zb = 3.1,
                va = 1 // 2,
                vb = -1 // 4,
                mua = 1 // 8,
                mub = 0,
                wa = 1,
                wb = 1024,
                m = 2,
                q = 1,
            ),
            # Planar guide with unequal local magnitudes.
            make_case(
                T;
                vector = false,
                za = 1.0,
                zb = 2.0,
                va = 1 // 4,
                vb = -1 // 4,
                mua = 1 // 32,
                mub = 1 // 64,
                wa = 1,
                wb = 3,
                m = 1,
                q = 1,
            ),
        )
        rng = Xoshiro(31)
        for case in cases
            Ma, Mb = Q(case.wa) * Q(case.m), Q(case.wb) * Q(case.m)
            Ca, Cb = Q(case.wa) * case.field_a.B, Q(case.wb) * case.field_b.B
            va, vb, mua, mub = map(x -> Q(T(x)), (case.va, case.vb, case.mua, case.mub))
            before = Ma * va^2 / 2 + Mb * vb^2 / 2 + Ca * mua + Cb * mub
            momentum = Ma * va + Mb * vb
            for _ = 1:64
                a, b, ma, mb, energy, impulse = row(T, case, rng)
                @test ma >= 0 && mb >= 0 && all(isfinite, (a, b, ma, mb))
                after = Ma * Q(a)^2 / 2 + Mb * Q(b)^2 / 2 + Ca * Q(ma) + Cb * Q(mb)
                @test after - before == energy
                @test Ma * Q(a) + Mb * Q(b) - momentum == impulse
                @test abs(energy) <= 8Q(eps(T)) * before
                scale = Ma * (abs(Q(a)) + abs(va)) + Mb * (abs(Q(b)) + abs(vb))
                @test abs(impulse) <= 4Q(eps(T)) * scale + (Ma + Mb) * Q(floatmin(T))
                if case.vector
                    κ = BigFloat(case.m) / BigFloat(case.q)
                    @test case.oracle_a.B + κ * case.oracle_a.torsion * BigFloat(a) > 0
                    @test case.oracle_b.B + κ * case.oracle_b.torsion * BigFloat(b) > 0
                end
            end
        end

        # A torsion change below -|B| over the whole shell has no admissible
        # positive B*par and must reject rather than loop.
        bad = make_case(
            T;
            vector = true,
            za = 0.3,
            zb = 0.3,
            va = 1 // 4,
            vb = 1 // 4,
            mua = 1 // 32,
            mub = 1 // 32,
            wa = 1,
            wb = 1,
            m = 1000,
            q = -1,
        )
        @test_throws ArgumentError row(T, bad, Xoshiro(5))
    end
end

function fixture(
    ::Type{T};
    geometry = :vector,
    rng = Xoshiro(2718),
    law = :mirror_thermal,
    interspecies = false,
    midpoint = nothing,
) where {T}
    g = FourierGrid((4, 3, LZ), (T(4), T(3), T(LZ)))
    cells = CartesianIndices(g.n)
    ncell = length(cells)
    light = GyrocentreSet{T}(interspecies ? ncell : 2ncell; q = one(T), m = one(T))
    heavy = GyrocentreSet{T}(interspecies ? ncell : 0; q = one(T), m = T(4))
    offsets = ((T(1 // 4), T(1 // 4), T(1 // 4)), (T(1 // 2), T(3 // 4), T(5 // 8)))
    nlight = nheavy = 0
    for (c, I) in enumerate(cells), (s, offset) in enumerate(offsets)
        target, index = if interspecies && s == 2
            nheavy += 1
            heavy, nheavy
        else
            nlight += 1
            light, nlight
        end
        for d = 1:3
            target.X[d][index] = T(I[d] - 1) + offset[d]
        end
        target.vpar[index] = isodd(c + s) ? T(1 // 4) : T(-1 // 8)
        target.mu[index] = s == 1 ? T(1 // 64) : T(1 // 32)
        target.weight[index] = target === heavy ? T(1 // 2) : one(T)
    end
    populations = interspecies ? [light, heavy] : [light]
    # A midpoint (vpar, mu) builds the collisionless mover twin of the same
    # markers, started from the state left by a pair half.
    collide = midpoint === nothing
    if !collide
        for (k, p) in enumerate(populations)
            copyto!(p.vpar, midpoint.vpar[k])
            copyto!(p.mu, midpoint.mu[k])
        end
    end
    st = SlabGyrokineticPIC(
        g,
        populations;
        B0 = one(T),
        Te = one(T),
        nring = 4,
        pair_collision_rate = collide ? T(64) : zero(T),
        pair_collision_populations = collide && interspecies ? (1, 2) : nothing,
        pair_collision_law = collide ? law : :default,
        collision_rng = collide ? rng : nothing,
        mirror_amplitude = T(1 // 2),
        mirror_y_amplitude = geometry === :vector ? T(1 // 2) : zero(T),
    )
    init!(st, populations)
    return st, populations
end

stream(rng) = rand(deepcopy(rng), UInt64, 8)
function snapshot(st, populations)
    report = st.pair.report[]
    return (
        fields = (copy(st.rho_gc), copy(st.phi)),
        phase = (st.time, st.step, st.last_dt, st.last_report),
        markers = [deepcopy(H._sg_arrays(p)) for p in populations],
        radii = deepcopy(st._radius),
        stream = stream(st.pair.rng),
        ledger = (
            report.relaxed_pairs,
            report.kinetic_rounding,
            report.field_energy_change,
            report.parallel_rounding,
        ),
    )
end

# Exact weighted kinetic energy with the local represented magnitudes, and
# the scalar weighted parallel momentum, of a stage and its moments.
function stage_ledger(st, stage, moments)
    energy = momentum = zero(Q)
    for (k, p) in enumerate(st.owners), i in eachindex(p.weight)
        w, m, v = Q(p.weight[i]), Q(p.m), Q(stage[k].vpar[i])
        B = H._sg_mirror_field(st.mirror, stage[k].X[3][i], st.g.L[3], st.B0).B
        energy += w * m * v^2 / 2 + w * Q(moments[k][i]) * B
        momentum += w * m * v
    end
    return energy, momentum
end

@testset "Integrated mirror thermal steps, schema 19 and continuation" begin
    for T in (Float32, Float64),
        (geometry, interspecies) in ((:planar, false), (:vector, false), (:vector, true))

        @testset "$T $geometry interspecies=$interspecies" begin
            vector = geometry === :vector
            # One source half on a private instance: exact ledger, moved
            # parallel velocities and admitted B*par at the frozen positions.
            ledger_st, ledger_populations = fixture(T; geometry, interspecies)
            stage = [H._SlabGyroStage(T, n) for n in ledger_st._counts]
            H._sg_copy!(stage, ledger_populations)
            H._sg_activate_collision!(ledger_st, ledger_st.pair)
            energy0, momentum0 = stage_ledger(ledger_st, stage, ledger_st.pair.mu)
            event = H._sg_stage_collision!(ledger_st, stage, ledger_st.pair, one(T))
            energy1, momentum1 = stage_ledger(ledger_st, stage, ledger_st.pair.mu)
            @test event.count > 0
            @test energy1 - energy0 == event.energy
            @test momentum1 - momentum0 == event.impulse
            @test abs(event.energy) <= 16Q(eps(T)) * energy0
            @test any(k -> stage[k].vpar != ledger_populations[k].vpar, eachindex(stage))
            @test all(k -> stage[k].X == ledger_populations[k].X, eachindex(stage))
            if vector
                for (k, p) in enumerate(ledger_populations), i in eachindex(p.weight)
                    oracle = oracle_field(T(1 // 2), T(1 // 2), p.X[3][i], LZ, 1)
                    κ = BigFloat(p.m) / BigFloat(p.q)
                    @test oracle.B + κ * oracle.torsion * BigFloat(stage[k].vpar[i]) > 0
                end
            end

            # Replay step! half by half with the same seed: the opening half
            # on the initial markers, the RK4 mover of a collisionless twin
            # started from the post-half markers and moments, and the closing
            # half on the moved markers with the continued trial stream.
            h = T(1 // 32)
            replay, replay_populations = fixture(T; geometry, interspecies)
            law = H._sg_collision_law(T, replay.pair, h)
            H._sg_activate_collision!(replay, replay.pair)
            half = [H._SlabGyroStage(T, n) for n in replay._counts]
            H._sg_copy!(half, replay_populations)
            energy_old, momentum_old = stage_ledger(replay, half, replay.pair.mu)
            opening_half = H._sg_stage_collision!(replay, half, replay.pair, law)
            energy_mid, momentum_mid = stage_ledger(replay, half, replay.pair.mu)
            midpoint = (vpar = [copy(s.vpar) for s in half], mu = deepcopy(replay.pair.mu))
            twin, twin_populations = fixture(T; geometry, interspecies, midpoint)
            step!(twin, twin_populations, h)
            moved = [H._SlabGyroStage(T, n) for n in replay._counts]
            H._sg_copy!(moved, twin_populations)
            energy_moved, momentum_moved = stage_ledger(replay, moved, replay.pair.mu)
            closing_half = H._sg_stage_collision!(replay, moved, replay.pair, law)
            energy_new, momentum_new = stage_ledger(replay, moved, replay.pair.mu)
            @test energy_mid - energy_old == opening_half.energy
            @test energy_new - energy_moved == closing_half.energy

            owner_rng = Xoshiro(2718)
            seed_stream = stream(owner_rng)
            st, populations = fixture(T; geometry, interspecies, rng = owner_rng)
            step!(st, populations, h)
            @test stream(owner_rng) == seed_stream
            d = slab_gyrokinetic_diagnostics(st)
            receipt = d.last_pair_collision
            @test receipt isa H._SlabPairReport
            @test all(>(0), receipt.relaxed_pairs)
            # The published receipt is the sum of both replayed halves, and the
            # published endpoint is the replayed one.
            @test receipt.relaxed_pairs == (opening_half.count, closing_half.count)
            @test receipt.kinetic_rounding == opening_half.energy + closing_half.energy
            @test receipt.parallel_rounding == opening_half.impulse + closing_half.impulse
            @test all(
                k -> populations[k].X == moved[k].X && populations[k].vpar == moved[k].vpar,
                eachindex(populations),
            )
            @test all(k -> populations[k].mu == replay.pair.mu[k], eachindex(populations))
            @test stream(st.pair.rng) == stream(replay.pair.trial_rng)
            # Diagnostics change = pair receipt + mover change, exactly.
            energy_published, momentum_published =
                stage_ledger(st, populations, map(p -> p.mu, populations))
            @test energy_published == energy_new
            @test momentum_published == momentum_new
            @test energy_published - energy_old ==
                  receipt.kinetic_rounding + (energy_moved - energy_mid)
            @test momentum_published - momentum_old ==
                  receipt.parallel_rounding + (momentum_moved - momentum_mid)
            @test d.parallel_momentum == H._from_exact(T, momentum_published)
            kinetic_scale = Q(d.energy.parallel) + Q(d.energy.magnetic_moment)
            @test abs(receipt.kinetic_rounding) <= 64Q(eps(T)) * kinetic_scale
            momentum_scale = sum(
                Q(p.weight[i]) * Q(p.m) * abs(Q(p.vpar[i])) for p in populations for
                i in eachindex(p.weight)
            )
            @test abs(receipt.parallel_rounding) <= 64Q(eps(T)) * momentum_scale

            saved = H._checkpoint_state(st, populations)
            @test saved.schema === 19
            policy = if vector
                :cell_local_full_vector_mirror_parallel_Bstar_jacobian_microcanonical_relative_parallel
            else
                :cell_local_planar_mirror_local_B_microcanonical_relative_parallel
            end
            @test saved.configuration.pair_policy === policy
            @test saved.configuration.pair_weighting === (interspecies ? :weighted : :equal)
            interspecies && @test saved.configuration.pair_populations === (1, 2)

            mktempdir() do directory
                raw = joinpath(directory, "thermal.bin")
                archive = joinpath(directory, "thermal.run")
                save_checkpoint(raw, st, populations)
                archive_run(archive, st, populations; rng_seed = 2718)
                stable = snapshot(st, populations)
                rs, rp = fixture(T; geometry, interspecies, rng = Xoshiro(12))
                as, ap = fixture(T; geometry, interspecies, rng = Xoshiro(13))
                load_checkpoint!(rs, rp, raw)
                load_archive!(as, ap, archive)
                @test isequal(snapshot(rs, rp), stable)
                @test isequal(snapshot(as, ap), stable)
                step!(st, populations, h / 2)
                step!(rs, rp, h / 2)
                step!(as, ap, h / 2)
                after = snapshot(st, populations)
                @test isequal(snapshot(rs, rp), after)
                @test isequal(snapshot(as, ap), after)

                # The fixed-parallel mirror law keeps its own schema and
                # rejects the thermal payload without publishing it.
                legacy, legacy_populations = fixture(T; geometry, interspecies, law = :default)
                @test H._checkpoint_state(legacy, legacy_populations).schema ===
                      (interspecies ? 14 : 10)
                legacy_before = snapshot(legacy, legacy_populations)
                @test_throws ArgumentError H._restore_checkpoint_state!(
                    legacy,
                    legacy_populations,
                    saved,
                )
                @test isequal(snapshot(legacy, legacy_populations), legacy_before)
            end
        end
    end
end

@testset "Mirror thermal law admission" begin
    T = Float64
    g = FourierGrid((4, 3, LZ), (T(4), T(3), T(LZ)))
    p = GyrocentreSet{T}(2; q = one(T), m = one(T))
    p.X[1] .= (T(1 // 4), T(1 // 2))
    p.mu .= T(1 // 32)
    base = (B0 = one(T), Te = one(T), nring = 4)
    # No mirror guide.
    @test_throws ArgumentError SlabGyrokineticPIC(
        g,
        [p];
        base...,
        pair_collision_rate = one(T),
        collision_rng = Xoshiro(1),
        pair_collision_law = :mirror_thermal,
    )
    # No pair rate.
    @test_throws ArgumentError SlabGyrokineticPIC(
        g,
        [p];
        base...,
        mirror_amplitude = T(1 // 2),
        pair_collision_law = :mirror_thermal,
    )
    # Combined with pitch diffusion.
    @test_throws ArgumentError SlabGyrokineticPIC(
        g,
        [p];
        base...,
        mirror_amplitude = T(1 // 2),
        pitch_collision_rate = one(T),
        pair_collision_rate = one(T),
        collision_rng = Xoshiro(1),
        pair_collision_law = :mirror_thermal,
    )
    # The electromagnetic slab.
    @test_throws ArgumentError SlabGyrokineticPIC(
        g,
        [p];
        base...,
        mirror_amplitude = T(1 // 2),
        permeability = one(T),
        pair_collision_rate = one(T),
        collision_rng = Xoshiro(1),
        pair_collision_law = :mirror_thermal,
    )
    # Unknown law.
    @test_throws ArgumentError SlabGyrokineticPIC(
        g,
        [p];
        base...,
        mirror_amplitude = T(1 // 2),
        pair_collision_rate = one(T),
        collision_rng = Xoshiro(1),
        pair_collision_law = :thermal,
    )
    # The admitted law builds its own receipt type and schema.
    st = SlabGyrokineticPIC(
        g,
        [p];
        base...,
        mirror_amplitude = T(1 // 2),
        pair_collision_rate = one(T),
        collision_rng = Xoshiro(1),
        pair_collision_law = :mirror_thermal,
    )
    @test st.pair.thermal
    @test st.pair.report[] isa H._SlabPairReport
    @test H._sg_checkpoint_schema(st) === 19
end
end # module
