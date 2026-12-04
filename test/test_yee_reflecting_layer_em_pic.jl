module TestYeeReflectingLayerEMPIC
using HybridPlasmaPIC, Test, Serialization
include("yee_charge_oracle.jl")
const O = YeeChargeOracle
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

# Float64 only: the layer, receipt and ledger code is generic in T.
const T = Float64
# Unit length, eight cells, c = 1/2 and duration 1/8 (sub-CFL: c*dt < dx).
# The two-sided quadratic layer has width (2, 2) cells and peak rates (8, 4),
# so dt*max(peak)/4 = 1/4 < 1.
const N = 8
const STEP = 1 // 8
const DT = T(STEP)
const SPEED = 1 // 2
const CELLS = (2, 2)
const PEAKS = (8, 4)

const ROUGH = (law = :restitution, coefficient = 1, tangential = 1 // 2)
const PASSIVE = (law = :restitution, coefficient = 3 // 4)
const THERMAL = (law = :thermal, temperature = (8, 1 // 4, 1 // 4))
const WALLS = (
    specular = (particle_boundary = :specular,),
    restitution = (particle_boundary = :specular, normal_restitution = (3 // 4, 1)),
    multi = (particle_boundary = :specular, max_wall_contacts = 4),
    rough = (particle_boundary = :mixed, max_wall_contacts = 4, wall_laws = (ROUGH, PASSIVE)),
    thermal = (
        particle_boundary = :mixed,
        max_wall_contacts = 4,
        wall_laws = (THERMAL, PASSIVE),
        wall_seed = 29,
    ),
)
# (x, vx, vy, vz) rows. One slow marker meets one wall per step at most. The
# fast marker opens at 1/4 with normal -24 and meets three walls in the first
# step. The second fast marker meets the right plate before the left one.
const SLOW = ((1 // 4, -3 // 1, 1 // 4, 1 // 8),)
const FAST = ((1 // 4, -24 // 1, 3 // 8, -5 // 16),)
const PAIR = (FAST[1], (3 // 4, 20 // 1, -1 // 4, 1 // 8))
const ROWS = (specular = SLOW, restitution = SLOW, multi = FAST, rough = FAST, thermal = PAIR)

layer_options(peaks = PEAKS) = (cells = (CELLS,), peak_rate = (map(T, peaks),))

function model(wall; layer = nothing)
    return YeeElectromagneticPIC(
        YeeGrid((N,), (one(T),));
        shape = YeeTriangularCloud(T(3 // 16)),
        c = T(SPEED),
        conductive_layer = layer,
        wall...,
    )
end

function fixture(wall, rows; layer = nothing, fields = nothing)
    st = model(wall; layer)
    if fields !== nothing
        E, B = fields
        for c = 2:3
            copyto!(st.fields.E[c], E[c])
            copyto!(st.fields.B[c], B[c])
        end
    end
    ps = ParticleSet{1,T}(length(rows); q = T(1 // 4), m = T(3 // 2))
    for (p, row) in enumerate(rows)
        ps.x[1][p] = T(row[1])
        ps.weight[p] = T(1 // 2)
        for c = 1:3
            ps.v[c][p] = T(row[c+1])
        end
    end
    init!(st, ps)
    return st, ps
end

with_layer(wall, rows; fields = nothing) = fixture(wall, rows; layer = layer_options(), fields)

# Dyadic transverse fields with zero PEC endpoints and nonzero layer samples.
function opening_fields()
    fields = YeeFields(YeeGrid((N,), (one(T),)))
    for i = 2:N
        fields.E[2][i] = T((i - 1) // 64)
        fields.E[3][i] = T(-(i + 1) // 128)
    end
    for i = 1:N
        fields.B[2][i] = T(i // 256)
        fields.B[3][i] = T(-(2i - 1) // 512)
    end
    return fields.E, fields.B
end

# Documented profile: rate = peak*(depth/width)^2 at the Yee position xi in
# cells (node i-1 for Ey/Ez, centre i-1/2 for By/Bz) and r = dt*rate/4.
function cayley(xi)
    rate = zero(Q)
    left, right = CELLS
    xi < left && (rate += Q(PEAKS[1]) * ((left - xi) / left)^2)
    xi > N - right && (rate += Q(PEAKS[2]) * ((xi - (N - right)) / right)^2)
    r = Q(STEP) * rate / 4
    return (1 - r) / (1 + r)
end

# One independent damping half-step: each nonzero transverse sample becomes the
# nearest grid value of sample*factor. Returns the damped copies and the exact
# per-face energy decrease with metrics dx/2 (E) and c^2*dx/2 (B).
function damp(E, B)
    dx = Q(1 // N)
    outE, outB = map(copy, E), map(copy, B)
    loss = [zero(Q), zero(Q)]
    stages = ((outE, dx / 2, 0 // 1), (outB, Q(SPEED)^2 * dx / 2, 1 // 2))
    for (out, metric, offset) in stages, c = 2:3
        a = out[c]
        for i in eachindex(a)
            xi = Q(i - 1) + offset
            factor = cayley(xi)
            old = Q(a[i])
            (isone(factor) || iszero(old)) && continue
            exact = old * factor
            a[i] = H._from_exact(T, exact)
            @test O.rounded(a[i], exact)
            side = xi < N // 2 ? 1 : 2
            loss[side] += metric * (old^2 - Q(a[i])^2)
        end
    end
    return outE, outB, (loss[1], loss[2])
end

function kinetic(ps)
    energy = zero(Q)
    for p in eachindex(ps.weight)
        energy += Q(ps.m) * Q(ps.weight[p]) * sum(c -> Q(ps.v[c][p])^2, 1:3) / 2
    end
    return energy
end

function field_energy(E, B)
    electric = sum(x -> Q(x)^2, Iterators.flatten(E))
    magnetic = sum(x -> Q(x)^2, Iterators.flatten(B))
    return (electric + Q(SPEED)^2 * magnetic) * Q(1 // N) / 2
end

# Exact dx/2*sum(J*(E_old+E_new)) over all three electric components.
function source_work(old, new, J)
    total = zero(Q)
    for c = 1:3, i in eachindex(J[c])
        total += Q(J[c][i]) * (Q(old[c][i]) + Q(new[c][i]))
    end
    return Q(1 // N) * total / 2
end

# Plain structs hold their vectors by identity, so compare stored values.
stored(x) = x
stored(f::YeeFields) = (f.E, f.B)
receipt_values(::Nothing) = nothing
receipt_values(r) = map(name -> stored(getfield(r, name)), fieldnames(typeof(r)))
ledger_values(::Nothing) = nothing
ledger_values(l) = map(name -> getfield(l, name), fieldnames(typeof(l)))

function snapshot(st, ps)
    layer = st._layer === nothing ? nothing : st._layer.ledger[]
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
        ledger_values(layer),
    ))
end

# A rejected restore or step leaves every public and ledger value unchanged.
function rejects(state, target, target_ps)
    before = snapshot(target, target_ps)
    @test_throws ArgumentError H._restore_checkpoint_state!(target, target_ps, state)
    @test isequal(snapshot(target, target_ps), before)
end

function rejects_step(st, ps)
    before = snapshot(st, ps)
    @test_throws ArgumentError step!(st, ps, DT)
    @test isequal(snapshot(st, ps), before)
end

function saved_after(st, ps, dir, name)
    path = joinpath(dir, name)
    save_checkpoint(path, st, ps)
    return path, deserialize(path)
end

@testset "Reflecting walls admit the layer; invalid layers and steps reject" begin
    for wall in WALLS
        st, plain = model(wall; layer = layer_options()), model(wall)
        @test st._layer !== nothing
        @test H._ye_checkpoint_schema(st) === 17
        @test H._ye_checkpoint_schema(plain) in (10, 11, 12, 13, 16)
        @test H._ye_checkpoint_boundary_policies(st) == H._ye_checkpoint_boundary_policies(plain)
    end
    @test H._ye_checkpoint_schema(model(WALLS.rough)) === 16
    # Layer options are validated independently of the wall law.
    for bad in (
        (cells = (CELLS,), peak_rate = ((T(8), zero(T)),)),
        (cells = ((0, 2),), peak_rate = ((T(8), T(4)),)),
        (cells = ((4, 4),), peak_rate = ((T(8), T(4)),)),
        (cells = (CELLS,), peak_rate = ((T(8), T(4)),), profile = :linear),
        (cells = (CELLS,),),
    )
        @test_throws ArgumentError model(WALLS.specular; layer = bad)
    end

    # Both faces disabled select the unlayered map, schema and receipts.
    off = (cells = ((0, 0),), peak_rate = ((zero(T), zero(T)),))
    st, ps = fixture(WALLS.thermal, PAIR; layer = off)
    ref, ref_ps = fixture(WALLS.thermal, PAIR)
    @test st._layer === nothing
    @test H._ye_checkpoint_schema(st) === 13
    for _ = 1:2
        step!(st, ps, DT)
        step!(ref, ref_ps, DT)
    end
    @test isequal(snapshot(st, ps), snapshot(ref, ref_ps))

    # dt*max(peak)/4 = 40/32 >= 1 rejects before any public change.
    hot, hot_ps = fixture(WALLS.rough, FAST; layer = layer_options((40, 4)))
    rejects_step(hot, hot_ps)
    @test hot._layer.damping[] === nothing

    # The third contact exceeds a budget of two after the first damping.
    tight_wall = merge(WALLS.rough, (max_wall_contacts = 2,))
    tight, tight_ps = with_layer(tight_wall, FAST; fields = opening_fields())
    rejects_step(tight, tight_ps)
    @test tight._specular.history[] === nothing
end

@testset "First step: damp, reflected drift and sourced map, final kick, damp" begin
    F0 = opening_fields()
    D1E, D1B, first_loss = damp(F0...)
    @test !isequal(D1E, F0[1]) && !isequal(D1B, F0[2])
    @test all(>(0), first_loss)
    layered, ps = with_layer(WALLS.rough, FAST; fields = F0)
    # The unlayered map started from the first-damped field is the oracle
    # for every stage before the second damping half-step.
    plain, plain_ps = fixture(WALLS.rough, FAST; fields = (D1E, D1B))
    undamped, undamped_ps = fixture(WALLS.rough, FAST; fields = F0)
    @test isequal(layered.fields.E[1], plain.fields.E[1])
    opening = deepcopy((layered.fields.E, layered.fields.B))
    plain_opening = deepcopy(plain.fields.E)
    K0 = kinetic(ps)
    step!(layered, ps, DT)
    step!(plain, plain_ps, DT)
    step!(undamped, undamped_ps, DT)

    @test isequal(ps.x, plain_ps.x) && isequal(ps.v, plain_ps.v)
    # The opening cloud overlaps damped samples, so gathering from the
    # undamped field gives a different first kick.
    @test !isequal(ps.v, undamped_ps.v)
    receipt, reference = layered._specular.history[], plain._specular.history[]
    @test [c.contact.side for c in receipt.contacts] == [:left, :right, :left]
    @test isequal(receipt.contacts, reference.contacts)
    @test isequal(receipt.legs, reference.legs)
    @test isequal(layered.last_impulse, plain.last_impulse)
    @test isequal((receipt.fields.E, receipt.fields.B), opening)

    CE, CB, final_loss = damp(plain.fields.E, plain.fields.B)
    @test isequal(layered.fields.E, CE) && isequal(layered.fields.B, CB)
    @test !isequal(layered.fields.B, plain.fields.B)
    ledger = layered._layer.ledger[]
    losses = map(+, first_loss, final_loss)
    @test ledger.last_face_loss == ledger.total_face_loss == losses
    work = source_work(plain_opening, plain.fields.E, plain.last_impulse)
    @test ledger.last_work == ledger.total_work == work
    @test O.rounded(layered.last_work[], work)
    U0, U1 = field_energy(opening...), field_energy(layered.fields.E, layered.fields.B)
    @test ledger.initial_energy == U0
    @test ledger.last_defect == ledger.total_defect == U1 - U0 + sum(losses) + work
    @test O.rounded(layered.last_physical_energy_change[], kinetic(ps) - K0 + U1 - U0)

    diagnostics = yee_electromagnetic_diagnostics(layered, ps)
    @test diagnostics.conductive_layer.last_face_loss == losses
    @test isequal(
        diagnostics.specular_wall,
        yee_electromagnetic_diagnostics(plain, plain_ps).specular_wall,
    )
end

@testset "Layer and energy ledgers over diffuse and passive reflections" begin
    st, ps = with_layer(WALLS.thermal, PAIR)
    initial = field_energy(st.fields.E, st.fields.B)
    @test st._layer.ledger[].initial_energy == initial
    z = zero(Q)
    faces, work, defect, contacts = (z, z), z, z, 0
    for _ = 1:3
        K0, U0 = kinetic(ps), field_energy(st.fields.E, st.fields.B)
        step!(st, ps, DT)
        K1, U1 = kinetic(ps), field_energy(st.fields.E, st.fields.B)
        ledger = st._layer.ledger[]
        loss = ledger.last_face_loss
        @test all(>=(0), loss)
        @test ledger.last_defect == U1 - U0 + sum(loss) + ledger.last_work
        @test O.rounded(st.last_work[], ledger.last_work)
        @test O.rounded(st.last_physical_energy_change[], K1 + U1 - K0 - U0)
        faces = map(+, faces, loss)
        work += ledger.last_work
        defect += ledger.last_defect
        @test ledger.total_face_loss == faces
        @test ledger.total_work == work && ledger.total_defect == defect
        @test U1 + sum(faces) + work - initial == defect
        diagnostics = yee_electromagnetic_diagnostics(st, ps)
        @test diagnostics.conductive_layer.cumulative_face_loss == faces
        contacts += length(diagnostics.specular_wall.contacts)
    end
    # The first step alone has a thermal contact for the first marker and
    # passive-then-thermal contacts for the second.
    @test contacts >= 3
    @test all(>(0), faces)
end

@testset "Schema 17 checkpoint, archive and continuation for every wall law" begin
    for name in keys(WALLS)
        wall, rows = WALLS[name], ROWS[name]
        st, ps = with_layer(wall, rows)
        step!(st, ps, DT)
        # The second step opens with nonzero transverse fields in the layer.
        opening = deepcopy((st.fields.E, st.fields.B))
        step!(st, ps, DT)
        receipt = st._specular.history[]
        @test isequal((receipt.fields.E, receipt.fields.B), opening)
        mktempdir() do dir
            path, saved = saved_after(st, ps, dir, "layered.bin")
            archive = joinpath(dir, "layered_archive.bin")
            archive_run(archive, st, ps; rng_seed = 5)
            @test saved.integrator === :yee_electromagnetic_pic && saved.schema_version === 17
            @test saved.event_policy === H._ye_checkpoint_boundary_policies(model(wall))[3]
            @test saved.layer.cells == (CELLS,)
            description = load_archive(archive).meta.boundary_desc
            @test endswith(description, " with transverse conductive layer")

            restored, restored_ps = with_layer(wall, rows)
            load_checkpoint!(restored, restored_ps, path)
            @test isequal(snapshot(restored, restored_ps), snapshot(st, ps))
            archived, archived_ps = with_layer(wall, rows)
            load_archive!(archived, archived_ps, archive)
            @test isequal(snapshot(archived, archived_ps), snapshot(st, ps))
            for _ = 1:2
                step!(st, ps, DT)
                step!(restored, restored_ps, DT)
            end
            @test isequal(snapshot(restored, restored_ps), snapshot(st, ps))
        end
    end
end

@testset "Schema 17 rejects tampering and other layers; unlayered schemas load" begin
    fresh() = with_layer(WALLS.thermal, PAIR)
    unlayered() = fixture(WALLS.thermal, PAIR)
    st, ps = fresh()
    plain, plain_ps = unlayered()
    for _ = 1:2
        step!(st, ps, DT)
        step!(plain, plain_ps, DT)
    end
    mktempdir() do dir
        _, saved = saved_after(st, ps, dir, "layered.bin")

        # Shift the last and cumulative left-face loss and the cumulative
        # defect together: the cumulative balance still holds, so only the
        # replayed damping half-steps detect the change.
        h = saved.layer_history
        shift = Q(1 // 1024)
        shifted = merge(
            h,
            (
                last_face_loss = (h.last_face_loss[1] + shift, h.last_face_loss[2]),
                total_face_loss = (h.total_face_loss[1] + shift, h.total_face_loss[2]),
                total_defect = h.total_defect + shift,
            ),
        )
        rejects(merge(saved, (layer_history = shifted,)), fresh()...)

        # A changed layer sample in the undamped opening snapshot.
        r = saved.specular_history
        E = map(copy, r.fields.E)
        E[2][2] = nextfloat(E[2][2])
        moved = H._YeeEMMixedReflectionReceipt{T}(
            r.time,
            YeeFields{1,T}(E, map(copy, r.fields.B)),
            map(copy, r.positions),
            map(v -> map(copy, v), r.velocities),
            copy(r.contacts),
            copy(r.legs),
        )
        rejects(merge(saved, (specular_history = moved,)), fresh()...)

        # A changed closing layer sample breaks the field balance.
        closing = map(copy, saved.fields.E)
        closing[3][N] = nextfloat(closing[3][N])
        rejects(merge(saved, (fields = (E = closing, B = saved.fields.B),)), fresh()...)

        rejects(merge(saved, (schema_version = 13,)), fresh()...)
        rejects(saved, unlayered()...)
        rejects(saved, fixture(WALLS.thermal, PAIR; layer = layer_options((8, 2)))...)

        # The unlayered mixed schema 13 still loads and cannot enter a layer.
        path13, saved13 = saved_after(plain, plain_ps, dir, "plain.bin")
        @test saved13.schema_version === 13
        restored, restored_ps = unlayered()
        load_checkpoint!(restored, restored_ps, path13)
        @test isequal(snapshot(restored, restored_ps), snapshot(plain, plain_ps))
        rejects(saved13, fresh()...)
    end

    # Tampered contact receipt after the three-contact rough step.
    rough, rough_ps = with_layer(WALLS.rough, FAST)
    step!(rough, rough_ps, DT)
    mktempdir() do dir
        _, saved = saved_after(rough, rough_ps, dir, "rough.bin")
        r = saved.specular_history
        contacts = copy(r.contacts)
        contacts[1] = merge(contacts[1], (wall_heat = contacts[1].wall_heat + 1,))
        tampered = H._YeeEMMixedReflectionReceipt{T}(
            r.time,
            r.fields,
            r.positions,
            r.velocities,
            contacts,
            r.legs,
        )
        rejects(merge(saved, (specular_history = tampered,)), with_layer(WALLS.rough, FAST)...)
    end
end
end
