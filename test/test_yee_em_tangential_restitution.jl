module TestYeeEMTangentialRestitution
using HybridPlasmaPIC, Test, Serialization
include("yee_charge_oracle.jl")
const O = YeeChargeOracle
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

# Three-contact flight from docs/YEE_TERMINAL_CAPTURE.md: unit length, eight
# cells, duration 1/8, opening center 1/4 and drift normal -24. Elastic normal
# contacts fall at 1/96 (left), 5/96 (right) and 9/96 (left) and the drift
# closes at 3/4. Every tangent below is dyadic unless a test says otherwise.
const TANGENTIAL_DT = 1 // 8
const OPENING = (1 // 4, -24 // 1, 3 // 8, -5 // 16)

rough(e_t; e_n = 1) = (law = :restitution, coefficient = e_n, tangential = e_t)

function model(::Type{T}, left, right = :specular; contacts = 3) where {T}
    return YeeElectromagneticPIC(
        YeeGrid((8,), (one(T),));
        shape = YeeTriangularCloud(T(3 // 16)),
        c = T(1 // 2),
        particle_boundary = :mixed,
        max_wall_contacts = contacts,
        wall_laws = (left, right),
    )
end

function fixture(::Type{T}, left, right = :specular; q = zero(T), contacts = 3) where {T}
    st = model(T, left, right; contacts)
    ps = ParticleSet{1,T}(1; q = q, m = T(3 // 2))
    ps.x[1][1] = T(OPENING[1])
    ps.weight[1] = T(1 // 2)
    for c = 1:3
        ps.v[c][1] = T(OPENING[c+1])
    end
    init!(st, ps)
    return st, ps
end

function snapshot(st, ps)
    return deepcopy((
        ps.x,
        ps.v,
        ps.weight,
        ps.id,
        ps.tag,
        st.fields.E,
        st.fields.B,
        st.time[],
        st.step[],
        st.last_dt[],
        st.right_plate_charge[],
        st.last_impulse,
        st.last_work[],
        st.last_modified_energy_defect[],
        st.last_physical_energy_change[],
        receipt_values(st._specular.history[]),
    ))
end

# Receipts are plain structs, so compare their stored values rather than
# object identity of the vectors they hold.
receipt_values(::Nothing) = nothing
receipt_values(r) = (r.time, r.fields.E, r.fields.B, r.positions, r.velocities, r.contacts, r.legs)
without_history(s) = (; (key => value for (key, value) in pairs(s) if key !== :specular_history)...)

kinetic(ps) = Q(ps.m) * Q(ps.weight[1]) * sum(Q(ps.v[c][1])^2 for c = 1:3) / 2

# Independent path average of the clamped physical cloud against nodal hats.
function pathnodes(x, y, g, a)
    x, y, a, L = Q(x), Q(y), Q(a), Q(g.L[1])
    x == y && return O.cloud_nodes(x, g.n[1], L, a)
    lo, hi = minmax(x, y)
    knots = Q[lo, hi]
    for node = 0:g.n[1], shift in (-a, zero(Q), a)
        knot = node * L / g.n[1] + shift
        lo < knot < hi && push!(knots, knot)
    end
    return [
        O.polynomial_integral(s -> O.cloud_nodes(s, g.n[1], L, a)[j], knots) / (hi - lo) for
        j = 1:g.n[1]+1
    ]
end

@testset "Tangential restitution admission and smooth normalization" begin
    for T in (Float32, Float64)
        for bad in (
            rough(-1 // 10),
            rough(11 // 10),
            rough(T(NaN)),
            rough(T(Inf)),
            rough(true),
            rough(false),
            rough("half"),
            rough(1 - Q(eps(T)) / 8),
            rough(Q(nextfloat(zero(T))) / 4),
            (law = :restitution, coefficient = 1, tangential = 1 // 2, extra = 1),
            (law = :restitution, tangential = 1 // 2, extra = 1),
            (law = :thermal, temperature = (1, 1, 1), tangential = 1 // 2),
            (law = :restitution, coefficient = 0, tangential = 1 // 2),
        )
            @test_throws ArgumentError model(T, bad)
            @test_throws ArgumentError model(T, :specular, bad)
        end
        # A rough-only pair has no diffuse plate, so a seed is rejected.
        @test_throws ArgumentError YeeElectromagneticPIC(
            YeeGrid((8,), (one(T),));
            shape = YeeTriangularCloud(T(3 // 16)),
            particle_boundary = :mixed,
            wall_laws = (rough(1 // 2), :specular),
            wall_seed = 3,
        )

        smooth = model(T, rough(1))
        @test H._ye_mixed_reflection(smooth).laws === (:specular, :specular)
        @test H._ye_checkpoint_schema(smooth) === 13
        passive = model(T, rough(1.0; e_n = 3 // 4))
        @test H._ye_mixed_reflection(passive).laws[1] ===
              (law = :restitution, coefficient = T(3 // 4))
        @test H._ye_checkpoint_schema(passive) === 13
        rough_model = model(T, :specular, rough(1 // 3; e_n = 3 // 4))
        @test H._ye_mixed_reflection(rough_model).laws[2] ===
              (law = :restitution, coefficient = T(3 // 4), tangential = T(1 // 3))
        @test H._ye_checkpoint_schema(rough_model) === 16
        @test H._ye_mixed_reflection(model(T, rough(-0.0))).laws[1].tangential === zero(T)
    end
end

@testset "Rough left plate: exact three-contact receipts and wall ledger" begin
    for T in (Float32, Float64), e_t in (1 // 2, 0 // 1, 1 // 3)
        st, ps = fixture(T, rough(e_t))
        before = kinetic(ps)
        step!(st, ps, T(TANGENTIAL_DT))
        wall = yee_electromagnetic_diagnostics(st, ps).specular_wall
        M = Q(T(3 // 2)) * Q(T(1 // 2))
        E = Q(T(e_t))
        t0 = (Q(OPENING[3]), Q(OPENING[4]))
        legs = wall.legs
        @test length(legs) == 4
        tangents = [Q.(leg.velocity[2:3]) for leg in legs]
        @test tangents[1] == t0
        @test tangents[3] == tangents[2]
        # Each left contact rounds the exact scaled stored tangent to nearest.
        for (incoming, outgoing) in ((tangents[1], tangents[2]), (tangents[3], tangents[4])),
            c = 1:2

            @test O.rounded(T(outgoing[c]), E * incoming[c])
        end
        if ispow2(denominator(e_t))
            @test tangents[2] == E .* t0
            @test tangents[4] == E^2 .* t0
        end
        normals = Q[-24, 24, -24, 24]
        opened = Q[0, 1//96, 5//96, 9//96]
        closed = Q[1//96, 5//96, 9//96, TANGENTIAL_DT]
        starts = Q[1//4, 0, 1, 0]
        finishes = Q[0, 1, 0, 3//4]
        for k = 1:4
            leg = legs[k]
            @test (leg.population, leg.slot) == (1, 1)
            @test (leg.opened, leg.closed, leg.start) == (opened[k], closed[k], starts[k])
            @test leg.ideal_finish == leg.deposited_finish == finishes[k]
            @test leg.velocity[1] == normals[k]
        end

        contacts = wall.contacts
        @test length(contacts) == 3
        sides = (:left, :right, :left)
        heats, impulses = Q[], NTuple{3,Q}[]
        for k = 1:3
            entry = contacts[k]
            incoming = (normals[k], tangents[k]...)
            outgoing = (normals[k+1], tangents[k+1]...)
            heat = M * (sum(abs2, incoming) - sum(abs2, outgoing)) / 2
            impulse = map((u, v) -> M * (u - v), incoming, outgoing)
            push!(heats, heat)
            push!(impulses, impulse)
            @test entry.contact.side === sides[k]
            @test entry.contact.elapsed == closed[k]
            @test entry.ordinal == k
            @test entry.incoming == incoming
            @test entry.ideal_outgoing == outgoing
            if k == 3
                @test entry.stored_outgoing == outgoing
            else
                @test entry.stored_outgoing === nothing
            end
            @test entry.wall_heat == heat >= 0
            @test entry.wall_impulse == impulse
            @test entry.velocity_rounding_work == 0
            @test entry.contact.wall_momentum == impulse[1]
            @test entry.contact.position_rounding == 0
        end
        # The smooth right plate receives only the normal impulse 48M.
        @test heats[2] == 0 && impulses[2] == (48M, zero(Q), zero(Q))
        @test wall.wall_heat == (heats[1] + heats[3], zero(Q))
        @test wall.wall_vector_impulse == (map(+, impulses[1], impulses[3]), impulses[2])
        @test wall.wall_momentum == (-96M, 48M)
        @test wall.velocity_rounding_work == (zero(Q), zero(Q))
        @test wall.wall_work == (zero(Q), zero(Q))
        # A zero-charge marker keeps its drift through both kicks, so the
        # summed wall heat is exactly the measured kinetic loss.
        @test wall.represented_kinetic_loss == heats[1] + heats[3] == before - kinetic(ps)
        @test Q(ps.x[1][1]) == 3 // 4
        @test (Q(ps.v[1][1]), Q(ps.v[2][1]), Q(ps.v[3][1])) == (24, tangents[4]...)
        @test all(a -> all(iszero, a), st.last_impulse)
        if e_t == 1 // 2
            @test heats[1] == M * (sum(abs2, t0) - sum(abs2, t0 ./ 2)) / 2
            @test tangents[4] == (3 // 32, -5 // 64)
        end
    end
end

@testset "Rough plate changes the transverse current of later legs" begin
    for T in (Float32, Float64)
        st, ps = fixture(T, rough(1 // 2); q = T(1 // 4))
        step!(st, ps, T(TANGENTIAL_DT))
        legs = yee_electromagnetic_diagnostics(st, ps).specular_wall.legs
        @test length(legs) == 4
        t0 = (Q(OPENING[3]), Q(OPENING[4]))
        expected_tangents = (t0, t0 ./ 2, t0 ./ 2, t0 ./ 4)
        for (k, leg) in enumerate(legs)
            @test Q.(leg.velocity[2:3]) == expected_tangents[k]
            @test leg.start + (leg.closed - leg.opened) * leg.velocity[1] == leg.ideal_finish
            if k < 4
                @test leg.ideal_finish == leg.deposited_finish
                @test leg.ideal_finish == (isodd(k) ? 0 : 1)
                @test legs[k+1].start == leg.ideal_finish
                @test legs[k+1].opened == leg.closed
                @test legs[k+1].velocity[1] == -leg.velocity[1]
            else
                @test leg.closed == TANGENTIAL_DT
            end
        end
        @test legs[1].opened == 0 && legs[1].start == OPENING[1]
        g, a = st.g, st.shape.half_width
        weight = Q(ps.q) * Q(ps.weight[1]) / Q(g.dx[1])
        for c = 2:3
            @test iszero(st.last_impulse[c][1]) && iszero(st.last_impulse[c][end])
            exact = zeros(Q, g.n[1] + 1)
            for leg in legs
                nodes = pathnodes(leg.start, leg.deposited_finish, g, a)
                exact .+= weight * (leg.closed - leg.opened) * leg.velocity[c] .* nodes
            end
            for j = 2:g.n[1]
                @test O.rounded(st.last_impulse[c][j], exact[j])
            end
            @test any(!iszero, st.last_impulse[c])
        end
    end
end

@testset "Contact budget rejection leaves the rough state unchanged" begin
    for T in (Float32, Float64)
        st, ps = fixture(T, rough(1 // 2); contacts = 2)
        before = snapshot(st, ps)
        @test_throws ArgumentError step!(st, ps, T(TANGENTIAL_DT))
        @test isequal(snapshot(st, ps), before)
        @test st._specular.history[] === nothing
    end
end

@testset "Schema 16 checkpoint, archive and continuation" begin
    for T in (Float32, Float64)
        st, ps = fixture(T, rough(1 // 2))
        step!(st, ps, T(TANGENTIAL_DT))
        mktempdir() do dir
            path, archive = joinpath(dir, "rough.bin"), joinpath(dir, "rough_archive.bin")
            save_checkpoint(path, st, ps)
            archive_run(archive, st, ps; rng_seed = 5)
            saved = deserialize(path)
            @test saved.integrator === :yee_electromagnetic_pic && saved.schema_version === 16
            @test saved.event_policy ===
                  :stationary_mixed_tangential_restitution_bounded_reflection
            @test saved.mixed_wall.laws ===
                  ((law = :restitution, coefficient = one(T), tangential = T(1 // 2)), :specular)
            @test saved.mixed_wall.seed === nothing
            state = load_archive(archive).state
            @test isequal(without_history(saved), without_history(state))
            @test isequal(
                receipt_values(saved.specular_history),
                receipt_values(state.specular_history),
            )
            @test saved.specular_history isa H._YeeEMMixedReflectionReceipt{T}

            restored, other = fixture(T, rough(1 // 2))
            load_checkpoint!(restored, other, path)
            @test isequal(snapshot(restored, other), snapshot(st, ps))
            @test isequal(
                yee_electromagnetic_diagnostics(restored, other).specular_wall,
                yee_electromagnetic_diagnostics(st, ps).specular_wall,
            )
            archived, archived_ps = fixture(T, rough(1 // 2))
            load_archive!(archived, archived_ps, archive)
            @test isequal(snapshot(archived, archived_ps), snapshot(st, ps))

            laws = saved.mixed_wall.laws
            tampered(left) =
                merge(saved, (mixed_wall = merge(saved.mixed_wall, (laws = (left, laws[2]),)),))
            for bad in (
                tampered(merge(laws[1], (tangential = T(1 // 4),))),
                tampered((law = :restitution, coefficient = laws[1].coefficient)),
                tampered(:specular),
                merge(saved, (schema_version = 13,)),
                merge(saved, (event_policy = :stationary_mixed_bounded_reflection,)),
            )
                target, target_ps = fixture(T, rough(1 // 2))
                before = snapshot(target, target_ps)
                @test_throws ArgumentError H._restore_checkpoint_state!(target, target_ps, bad)
                @test isequal(snapshot(target, target_ps), before)
            end
            # A rough checkpoint cannot enter a smooth or differently rough model.
            for law in (rough(1), rough(1 // 4))
                target, target_ps = fixture(T, law)
                before = snapshot(target, target_ps)
                @test_throws ArgumentError H._restore_checkpoint_state!(target, target_ps, saved)
                @test isequal(snapshot(target, target_ps), before)
            end

            # The next step reflects right, left (rough), right and closes at 1/4.
            step!(st, ps, T(TANGENTIAL_DT))
            step!(restored, other, T(TANGENTIAL_DT))
            @test isequal(snapshot(restored, other), snapshot(st, ps))
            @test Q(ps.x[1][1]) == 1 // 4
            @test (Q(ps.v[1][1]), Q(ps.v[2][1]), Q(ps.v[3][1])) == (-24, 3 // 64, -5 // 128)
            sides = [e.contact.side for e in st._specular.history[].contacts]
            @test sides == [:right, :left, :right]
        end
    end
end

@testset "Unit tangential coefficient keeps schema 13 and smooth tangents" begin
    for T in (Float32, Float64)
        st, ps = fixture(T, rough(1))
        step!(st, ps, T(TANGENTIAL_DT))
        saved = H._checkpoint_state(st, ps)
        @test saved.schema_version === 13
        @test saved.event_policy === :stationary_mixed_bounded_reflection
        @test (Q(ps.v[1][1]), Q(ps.v[2][1]), Q(ps.v[3][1])) == (24, OPENING[3], OPENING[4])
        @test yee_electromagnetic_diagnostics(st, ps).specular_wall.wall_heat ==
              (zero(Q), zero(Q))
        restored, other = fixture(T, :specular)
        H._restore_checkpoint_state!(restored, other, saved)
        @test isequal(snapshot(restored, other), snapshot(st, ps))
        target, target_ps = fixture(T, rough(1 // 2))
        @test_throws ArgumentError H._restore_checkpoint_state!(target, target_ps, saved)
    end
end
end
