using HybridPlasmaPIC, Random, Test

# test_yee_cpml.jl steps YeePML in Float64 only (D = 1 :quadratic oracle,
# D = 1:3 :cubic identity). This smoke check keeps the documented Float32
# path: a seeded pulse through every dimension must stay finite.
@testset "YeePML Float32 constructs and advances" begin
    for D = 1:3
        T = Float32
        n = ntuple(d -> 24 + 2d, D)
        g = YeeGrid(n, ntuple(d -> T(d + 1), D); boundaries = ntuple(_ -> :pec, D))
        vacuum = MaxwellVacuum(g; c = T(1))
        for c = 1:3, a in (vacuum.fields.E[c], vacuum.fields.B[c])
            for I in CartesianIndices(a)
                a[I] = T(sin(0.3 * sum(Tuple(I)) + c) * exp(-0.01 * sum(abs2, Tuple(I) .- 12)))
            end
        end
        apply_yee_pec!(vacuum.fields, g)
        h = T(0.4) * maxwell_cfl(vacuum)
        pml = YeePML(
            vacuum;
            dt = h,
            cells = ntuple(_ -> (4, 4), D),
            peak_rate = ntuple(_ -> (T(2), T(2)), D),
            profile = :quadratic,
        )
        init!(pml)
        for _ = 1:12
            step_maxwell!(pml, h)
        end
        @test all(a -> all(isfinite, a), (vacuum.fields.E..., vacuum.fields.B...))
        @test pml_diagnostics(pml) !== nothing
    end
end

# Vacuum entries skip the rational expression only when the rounding is certain.
@testset "Vacuum entries of a PML stage equal the rounded exact expression" begin
    H, Q = HybridPlasmaPIC, Rational{BigInt}
    rng = Xoshiro(20261219)
    for T in (Float32, Float64)
        g = YeeGrid((12, 5), (T(1.7), T(0.9)); boundaries = (:pec, :periodic))
        ka, kb = map(dx -> H._yp_double_word(Q(T(0.013)) / Q(dx)), g.dx)
        vacuum_value(old, ka, a, kb, b) =
            H._yp_linear_value(T, old, ((ka, a), (kb, (b[2], b[1]))))
        exact(old, a, b) =
            Q(old) +
            Q(T(0.013)) * ((Q(a[1]) - Q(a[2])) / Q(g.dx[1]) - (Q(b[1]) - Q(b[2])) / Q(g.dx[2]))
        accepted = 0
        for span in (0, 2, 60), _ = 1:400
            old, a1, a2, b1, b2 = ntuple(_ -> randn(rng, T) * T(2)^rand(rng, -span:span), 5)
            value = vacuum_value(old, ka, (a1, a2), kb, (b1, b2))
            value === nothing && continue
            accepted += 1
            @test value === H._from_exact(T, exact(old, (a1, a2), (b1, b2)))
        end
        @test accepted > 1000
        zeropair, onepair = (zero(T), zero(T)), (one(T), zero(T))
        @test vacuum_value(-zero(T), ka, zeropair, kb, zeropair) === zero(T)
        # A tie, an exact cancellation and an overflow are left to the rationals.
        unit = (1.0, 0.0)
        half = (eps(T) / 2, zero(T))
        @test vacuum_value(one(T), unit, half, unit, zeropair) === nothing
        @test vacuum_value(-one(T), unit, onepair, unit, zeropair) === nothing
        large = (floatmax(T), -floatmax(T))
        @test isnan(H._yp_double_word(Q(2)^-950)[1]) && H._yp_double_word(Q(0)) === (0.0, 0.0)
        @test vacuum_value(floatmax(T), unit, large, unit, zeropair) === nothing

        vacuum = MaxwellVacuum(g; c = T(1.1))
        for a in (vacuum.fields.E..., vacuum.fields.B...)
            a .= randn(rng, T, size(a))
        end
        apply_yee_pec!(vacuum.fields, g)
        pml = YeePML(
            vacuum;
            dt = T(0.4) * maxwell_cfl(vacuum),
            cells = ((0, 3), (0, 0)),
            peak_rate = ((zero(T), T(2)), (zero(T), zero(T))),
        )
        init!(pml)
        fields, c2 = vacuum.fields, Q(vacuum.c)^2
        for electric in (true, false)
            family = electric ? :E : :B
            old, source = getproperty(fields, family), electric ? fields.B : fields.E
            out, memory = map(similar, old), getproperty(pml._candidate_memory, family)
            zeros_before = getproperty(pml._memory, family)
            delta = Q(pml.dt)
            H._yp_stage!(out, old, source, memory, zeros_before, pml, delta, c2, Q(1), electric)
            for c = 1:3, I in CartesianIndices(out[c])
                node = H._yee_node(electric, c, 1)
                c == 1 || iszero(pml._axis_rate[1][node ? 1 : 2][I[1]]) || continue
                curl = H._yee_curl_exact(source, I, c, g, !electric)
                change = (electric ? c2 : -1) * delta * curl
                @test out[c][I] === H._from_exact(T, Q(old[c][I]) + change)
                @test all(a -> a === nothing || a[I] === zero(T), memory[c])
            end
        end
    end
end

# YeeConductiveLayer face accounting, run in both documented precisions.
module ConductiveLayerFaceTests
using HybridPlasmaPIC, Test
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

# D2: lower x and y layers (rates 2 and 6) overlap at the seeded Ez corner sample.
function corner_fixture(::Type{T}; face_accounting = true) where {T}
    g = YeeGrid((4, 4), (T(4), T(4)); boundaries = (:pec, :pec))
    vacuum = MaxwellVacuum(g; c = one(T))
    vacuum.fields.E[3][2, 2] = T(5 / 4)
    layer = YeeConductiveLayer(
        vacuum;
        dt = T(1 / 4),
        cells = ((2, 0), (2, 0)),
        peak_rate = ((T(2), zero(T)), (T(6), zero(T))),
        face_accounting,
    )
    return init!(layer)
end

# Independent face split from staggered coordinates and quadratic lower-face
# profiles: each nonzero rate shares the exact decrease of the same sample.
function corner_loss(layer, old, new)
    g = layer.inner.g
    face = zeros(Q, 2)
    inactive_unchanged = true
    for (electric, past, next) in ((true, old.E, new.E), (false, old.B, new.B))
        norm = prod(Q, g.dx) * (electric ? one(Q) : Q(layer.inner.c)^2) / 2
        for c = 1:3, I in CartesianIndices(past[c])
            x = ntuple(2) do d
                nodal = electric ? c != d : c == d
                Q(I[d] - 1) + (nodal ? 0 : 1 // 2)
            end
            lambda = (2 * (max(0, 2 - x[1]) / 2)^2, 6 * (max(0, 2 - x[2]) / 2)^2)
            loss = norm * (Q(past[c][I])^2 - Q(next[c][I])^2)
            if all(iszero, lambda)
                inactive_unchanged &= iszero(loss)
            else
                for d = 1:2
                    face[d] += loss * lambda[d] / sum(lambda)
                end
            end
        end
    end
    @test inactive_unchanged
    return face
end

@testset "Exact face accounting at a conductive overlap and restart" begin
    for T in (Float32, Float64)
        layer = corner_fixture(T)
        untracked = corner_fixture(T; face_accounting = false)
        before = deepcopy(layer.inner.fields)
        step_maxwell!(layer, layer.dt)
        step_maxwell!(untracked, untracked.dt)
        @test isequal(layer.inner.fields.E, untracked.inner.fields.E)
        @test isequal(layer.inner.fields.B, untracked.inner.fields.B)
        @test layer._predamped.E[3][2, 2] == T(35 // 36)

        # Replay the vacuum middle map from the independent first-half corner value.
        middle = MaxwellVacuum(layer.inner.g; c = one(T))
        middle.fields.E[3][2, 2] = T(35 // 36)
        step_maxwell!(middle, layer.dt)
        first = corner_loss(layer, before, layer._predamped)
        last = corner_loss(layer, middle.fields, layer.inner.fields)
        @test first[1] > 0 && first[2] == 3 * first[1]
        d = absorber_diagnostics(layer)
        @test d.last_face_loss == ((first[1] + last[1], zero(Q)), (first[2] + last[2], zero(Q)))
        @test d.total_face_loss == d.last_face_loss
        @test sum(sum, d.last_face_loss) == d.last_loss
        @test iszero(d.bookkeeping_residual)

        saved = deepcopy(H._checkpoint_state(layer))
        legacy = H._checkpoint_state(untracked)
        @test saved.schema_version === 2
        @test legacy.schema_version === 1 && !haskey(legacy, :last_face_loss)
        @test_throws ArgumentError H._restore_checkpoint_state!(untracked, saved)
        @test_throws ArgumentError H._restore_checkpoint_state!(layer, legacy)
        # Moving loss to an inactive face keeps the global ledger but is invalid.
        invalid_faces = (reverse(saved.last_face_loss[1]), saved.last_face_loss[2])
        corrupt = merge(saved, (last_face_loss = invalid_faces, total_face_loss = invalid_faces))
        @test_throws ArgumentError H._restore_checkpoint_state!(layer, corrupt)
        @test isequal(H._checkpoint_state(layer), saved)
        mktempdir() do dir
            raw, archive = joinpath(dir, "layer.bin"), joinpath(dir, "layer.archive")
            save_checkpoint(raw, layer)
            archive_run(archive, layer; rng_seed = 0)
            restored, archived = corner_fixture(T), corner_fixture(T)
            load_checkpoint!(restored, raw)
            load_archive!(archived, archive)
            for model in (layer, restored, archived)
                step_maxwell!(model, model.dt)
            end
            @test isequal(H._checkpoint_state(restored), H._checkpoint_state(layer))
            @test isequal(H._checkpoint_state(archived), H._checkpoint_state(layer))
        end
    end
end

@testset "Face ledger rollback after predamping" begin
    g = YeeGrid((6,), (6.0,); boundaries = (:pec,))
    vacuum = MaxwellVacuum(g)
    vacuum.fields.E[1][1] = floatmax(Float64) / 2
    layer = init!(
        YeeConductiveLayer(
            vacuum;
            dt = 1 / 4,
            cells = ((2, 0),),
            peak_rate = ((1.0, 0.0),),
            face_accounting = true,
        ),
    )
    saved = deepcopy(H._checkpoint_state(layer))
    impulse = map(a -> zeros(size(a)), vacuum.fields.E)
    impulse[1][1] = -floatmax(Float64)
    @test_throws ArgumentError("Maxwell stage produces a nonfinite field") (step_maxwell!(
        layer,
        layer.dt,
        impulse,
    ))
    @test layer._predamped.E[1][1] < vacuum.fields.E[1][1]
    @test isequal(H._checkpoint_state(layer), saved)
    step_maxwell!(layer, layer.dt)
    @test layer.ledger_step == 1 && layer.total_face_loss[1][1] > 0
end

function seed_pulse(g)
    model = MaxwellVacuum(g)
    bump(x) = abs(x - 0.42) < 1 / 12 ? cospi(6 * (x - 0.42))^2 : 0.0
    for (a, family, c) in ((model.fields.E[2], :electric, 2), (model.fields.B[3], :magnetic, 3))
        x = only(yee_coordinates(g, family, c))
        a .= bump.(x)
    end
    return model
end

# Energy of the inward characteristic E - cB (B centred on interior E samples).
function return_energy(m)
    E, B = m.fields.E[2], m.fields.B[3]
    x = only(yee_coordinates(m.g, :electric, 2))
    return m.g.dx[1] *
           sum((E[i] - (B[i-1] + B[i]) / 2)^2 / 4 for i = 2:(length(E)-1) if 1 / 4 <= x[i] <= 2 / 3)
end

@testset "Normal pulse-return comparison with a PEC termination" begin
    g = YeeGrid((128,), (1.0,); boundaries = (:pec,))
    absorbed, reference = seed_pulse(g), seed_pulse(g)
    h = 1 / 256
    layer = init!(
        YeeConductiveLayer(
            absorbed;
            dt = h,
            cells = ((0, 32),),
            peak_rate = ((0.0, 64.0),),
            face_accounting = true,
        ),
    )
    initial_energy = em_field_energy(reference)
    for _ = 1:288
        step_maxwell!(reference, h)
        step_maxwell!(layer, h)
    end
    returned_pec, returned_layer = return_energy(reference), return_energy(absorbed)
    @test returned_pec > initial_energy / 2
    @test returned_layer < returned_pec / 4
    @test layer.total_face_loss[1] == (zero(Q), layer.total_loss)
    @test layer.total_loss > Q(initial_energy) / 2
    @test iszero(absorber_diagnostics(layer).bookkeeping_residual)
    @info "Conductive normal pulse return" returned_layer returned_pec initial_energy
end
end
