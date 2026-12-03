using HybridPlasmaPIC, Test

# YeePML must construct, initialize and advance a seeded pulse through its
# public operations in every supported dimension and precision.
function yee_pml_pulse(::Type{T}, D) where {T}
    n = ntuple(d -> 24 + 2d, D)
    g = YeeGrid(n, ntuple(d -> T(d + 1), D); boundaries = ntuple(_ -> :pec, D))
    vacuum = MaxwellVacuum(g; c = T(1))
    for c = 1:3, a in (vacuum.fields.E[c], vacuum.fields.B[c])
        for I in CartesianIndices(a)
            a[I] = T(sin(0.3 * sum(Tuple(I)) + c) * exp(-0.01 * sum(abs2, Tuple(I) .- 12)))
        end
    end
    apply_yee_pec!(vacuum.fields, g)
    return vacuum
end

@testset "YeePML constructs and advances" begin
    for T in (Float32, Float64), D = 1:3
        vacuum = yee_pml_pulse(T, D)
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

module ConductiveLayerFaceTests
using HybridPlasmaPIC, Test
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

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

# Independent geometry using physical component staggering and lower-face
# profiles for this two-face fixture. Each nonzero rate shares the measured
# decrease of the same stored sample, including in the overlap corner.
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

        # Replay only the canonical vacuum middle field map, starting from
        # the independent first half solution for the seeded corner sample.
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
        # Moving a valid positive loss to an inactive face preserves the
        # global ledger but is still an invalid physical allocation.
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

function return_energy(m)
    # E - cB is the inward characteristic at the high x face. Centering
    # adjacent staggered B at every interior E sample gives a fixed monitor.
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
