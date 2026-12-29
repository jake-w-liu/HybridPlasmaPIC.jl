using HybridPlasmaPIC, Test
using Serialization: serialize
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("This test requires CUDA and cuFFT")
CUDA.allowscalar(false)

const H = 1 / 8
const PAIRS = (;
    pair_supply = (;
        rate = 16,
        capacity = 3,
        weight = 0.25,
        seed = 71,
        velocity = (0.25, -0.125, 0.5),
        tag = 7,
    )
)
const PHOTO = (;
    photoionization = (;
        capacity = 17,
        weight = 0.25,
        hazard = 6,
        photon_energy = 1.25,
        binding_energy = 1,
        seed = 22,
        tag = 18,
    )
)
const BATH = (; frequency = (1.0, 4.0), temperature = 0.5, seed = 17)
const ORDER = :bath_then_birth
const BIRTH_FIRST = :birth_then_bath
snap(st) = cuda_electrostatic_host_snapshot(st)
device(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
function residents(D, T, counts; tiny = false)
    return map(1:2) do s
        p = ParticleSet{D,T}(counts[s]; q = (2s - 3) / 8, m = 2s - 1)
        for j in eachindex(p.weight)
            p.id[j] = UInt64(3) << 40 | UInt64(2j + s)
            p.weight[j] = 1 / 4
            for d = 1:D
                p.x[d][j] = (s + j + 2d) / 8
            end
            p.v[1][j] = s / 8
            p.v[3][j] = tiny ? 4floatmin(T) : -j / 8
        end
        ParticleSet{D,T}(
            map(device, p.x),
            map(device, p.v),
            device(p.weight),
            device(p.id),
            device(p.tag),
            p.q,
            p.m,
        )
    end
end
function model(D, T; counts = (2, 3), shape = (CIC(), TSC(), PCS())[D], tiny = false, kwargs...)
    n = ntuple(d -> 7 - 2(d - 1), D)
    return cuda_electrostatic_stepper(
        n,
        T.(n),
        residents(D, T, counts; tiny);
        shape,
        dt = H,
        charge_sum = :signed_bins,
        kwargs...,
    )
end

function composition(D, T, law, bath)
    st = init!(model(D, T; velocity_bath = bath, source_order = ORDER, law...))
    initial = snap(st)
    @test initial.schema === (law === PAIRS ? 14 : 15)
    @test initial.bath_opening === nothing
    @test isequal(snap(step!(st; dt = 0)), initial)
    # Two independent isolated runs provide the full unrelaxed state,
    # including the tail, and the relaxed prefix with its transfer.
    birth = snap(step!(init!(model(D, T; law...))))
    relaxed = snap(step!(init!(model(D, T; velocity_bath = bath))))
    s = snap(step!(st))
    @test !all(a -> all(iszero, a), s.fields.E)
    @test isequal(s.fields, birth.fields) && isequal(s.fields, relaxed.fields)
    @test isequal(s.offsets, birth.offsets)
    @test isequal(s.bath_source, relaxed.bath_source)
    receipt = cuda_electrostatic_host_diagnostics(st)
    @test isequal(s.bath_source, receipt.bath_source)
    if law === PAIRS
        @test isequal(s.pair_source, birth.pair_source)
        @test receipt.pair_source.last_born == 2
    else
        @test isequal(s.photo_source, birth.photo_source)
        @test receipt.photoionization.last_born > 0
    end
    for (i, p) in enumerate(s.species)
        full = birth.species[i]
        part = relaxed.species[i]
        count = length(part.id)
        @test length(p.id) > count
        @test isequal((p.x, p.weight, p.id, p.tag), (full.x, full.weight, full.id, full.tag))
        for d = 1:3
            @test isequal(p.v[d][1:count], part.v[d])
            @test isequal(p.v[d][count+1:end], full.v[d][count+1:end])
            if iszero(bath.frequency[i])
                @test isempty(s.bath_opening[i][d])
            else
                @test isequal(s.bath_opening[i][d], full.v[d])
            end
        end
    end
    @test_throws ArgumentError init!(st)
    @test isequal(snap(st), s)
end

function continuation(D, T, law)
    make(counts) = model(D, T; counts, velocity_bath = BATH, source_order = ORDER, law...)
    live = init!(make((0, 0)))
    mktempdir() do dir
        raw, arc = joinpath(dir, "state"), joinpath(dir, "archive")
        for k = 0:3
            before = snap(live)
            save_checkpoint(raw, live)
            archive_run(arc, live; rng_seed = 21)
            after = snap(step!(live))
            @test after.step == k + 1
            if k == 0
                @test iszero(after.bath_source.last_work)
                @test all(iszero, after.bath_source.last_momentum)
                @test all(i -> isequal(after.bath_opening[i], after.species[i].v), 1:2)
            elseif k == 1
                @test !iszero(after.bath_source.last_work)
            end
            for (restore!, path) in ((load_checkpoint!, raw), (load_archive!, arc))
                dest = init!(make((1, 2)))
                restore!(dest, path)
                @test isequal(snap(dest), before)
                @test isequal(snap(step!(dest; dt = 0)), before)
                @test isequal(snap(step!(dest)), after)
            end
        end
    end
end

function tamper(T, law, order = ORDER)
    make() = init!(model(2, T; velocity_bath = BATH, source_order = order, law...))
    st = step!(make())
    s = snap(st)
    mktempdir() do dir
        path = joinpath(dir, "changed")
        for change in
            (:birth_opening, :birth_velocity, :closing, :order, :opening, :epoch, :schema, :work)
            bad = deepcopy(s)
            b = s.bath_source
            if change === :birth_opening
                bad.bath_opening[2][2][end] += T(1)
            elseif change === :birth_velocity
                bad.bath_opening[2][2][end] += T(1)
                bad.species[2].v[2][end] += T(1)
            elseif change === :closing
                bad.species[2].v[2][end] += T(1)
            elseif change === :order
                reverse_order = order === ORDER ? BIRTH_FIRST : ORDER
                bad = (;
                    bad...,
                    configuration = (; bad.configuration..., source_order = reverse_order),
                )
            elseif change === :opening
                bad.bath_opening[1][1][1] += T(1)
            elseif change === :epoch
                bad = (; bad..., bath_source = (; b..., epoch = one(UInt64)))
            elseif change === :schema
                bad = (; bad..., schema = s.schema - 6)
            else
                bad = (;
                    bad...,
                    bath_source = (;
                        b...,
                        last_work = b.last_work + 1,
                        total_work = b.total_work + 1,
                    ),
                )
            end
            serialize(path, bad)
            @test_throws ArgumentError load_checkpoint!(st, path)
            @test isequal(snap(st), s)
        end
        for (save, load) in (
            (save_checkpoint, load_checkpoint!),
            ((p, m) -> archive_run(p, m; rng_seed = 123), load_archive!),
        )
            save(path, st)
            data = read(path)
            witness = st.motion[2].bath.before[1]
            original = Array(witness)
            try
                copyto!(witness, length(witness), T[original[end]+1], 1, 1)
                @test_throws ArgumentError save(path, st)
                @test_throws ArgumentError step!(st; dt = 0)
                @test_throws ArgumentError snap(st)
                @test_throws ArgumentError step!(st)
                @test read(path) == data
            finally
                copyto!(witness, original)
            end
            @test isequal(snap(load(make(), path)), s)
        end
    end
end

function delayed_bath(T, law, order = ORDER)
    # Only the inactive species starts with positive weight. Arrange
    # the first pair at the second closing, with an exact optical tie.
    bath = (; BATH..., frequency = (0.0, 4.0))
    make(source) = model(1, T; velocity_bath = bath, source_order = order, source...)
    delayed = if law === PAIRS
        (; pair_supply = (; law.pair_supply..., rate = 4))
    else
        depth = first(snap(init!(make(law))).photo_source.lifetimes)[1]
        (; photoionization = (; law.photoionization..., hazard = depth / (2H)))
    end
    st = make(delayed)
    fill!(st.species[2].weight, zero(T))
    init!(st)
    @test step!(st).pair_supply.born == 0
    @test step!(st).pair_supply.born > 0
    newborn = snap(st)
    s = if order === ORDER
        st.bath = (; newborn.bath_source..., last_work = -1.0, total_work = -1.0)
        @test_throws "without active weight" step!(st; dt = 0)
        @test_throws "without active weight" step!(st)
        st.bath = newborn.bath_source
        @test isequal(snap(st), newborn)
        snap(step!(st))
    else
        @test !isequal(newborn.species[2].v, newborn.bath_opening[2])
        newborn
    end
    b = s.bath_source
    @test iszero(b.previous_work) && all(iszero, b.previous_momentum)
    @test !iszero(b.last_work)
    st.bath = (; b..., epoch = one(UInt64))
    @test_throws "bath epoch" step!(st)
    st.bath = b
    @test isequal(snap(st), s)
    mktempdir() do dir
        path = joinpath(dir, "history")
        previous = (0.0, 0.0, 1.0)
        for bad in (
            (; b..., previous_work = -1.0, total_work = -1.0 + b.last_work),
            (; b..., previous_momentum = previous, total_momentum = previous .+ b.last_momentum),
        )
            serialize(path, (; s..., bath_source = bad))
            @test_throws "first active weight" load_checkpoint!(st, path)
            @test isequal(snap(st), s)
            save_checkpoint(path, st)
            bytes = read(path)
            # A successful step would promote the fictitious total into
            # an otherwise admissible opening receipt at the next boundary.
            for state in (st, load_checkpoint!(init!(make(delayed)), path))
                state.bath = bad
                @test_throws "first active weight" save_checkpoint(path, state)
                @test_throws "first active weight" step!(state; dt = 0)
                @test_throws "first active weight" step!(state)
                state.bath = b
                @test isequal(snap(state), s)
            end
            @test read(path) == bytes
        end
        # At the next step the first nonzero opening transfer is valid.
        next = snap(step!(st))
        @test next.bath_source.previous_work == b.last_work
        save_checkpoint(path, st)
        @test isequal(snap(load_checkpoint!(make(delayed), path)), next)
    end
end

@testset "Cartesian bath precedes finite pair creation" begin
    for D = 1:3, T in (Float32, Float64), law in (PAIRS, PHOTO)
        @testset "D$D $T $(first(keys(law)))" begin
            composition(D, T, law, BATH)
            composition(D, T, law, (; BATH..., frequency = (2.0, 0.0), temperature = 0))
            continuation(D, T, law)
            D == 1 && delayed_bath(T, law)
            D == 2 && tamper(T, law)
        end
        GC.gc()
        CUDA.reclaim()
    end
    for law in (PAIRS, PHOTO)
        @test_throws ArgumentError model(1, Float32; velocity_bath = BATH, law...)
        @test_throws ArgumentError model(1, Float32; source_order = ORDER, law...)
        @test_throws ArgumentError model(
            1,
            Float32;
            source_order = ORDER,
            velocity_bath = BATH,
            law...,
            relativistic_c = 1,
        )
        @test_throws ArgumentError model(
            1,
            Float32;
            source_order = ORDER,
            velocity_bath = BATH,
            law...,
            coulomb = (;),
        )
        # The tentative tail exists when the second population's bath
        # rounds a normal transverse speed into the subnormal interval.
        st = init!(
            model(
                1,
                Float32;
                velocity_bath = (; frequency = (0, 16), temperature = 0, seed = 1),
                tiny = true,
                source_order = ORDER,
                law...,
            ),
        )
        before = snap(st)
        for attempt = 1:2
            @test_throws "Cartesian electrostatic velocity bath" step!(st)
            @test isequal(snap(st), before)
        end
    end
    @test_throws ArgumentError model(
        1,
        Float32;
        source_order = ORDER,
        velocity_bath = BATH,
        PAIRS...,
        PHOTO...,
    )
    @test_throws ArgumentError model(1, Float32; source_order = ORDER, velocity_bath = BATH)
end

@testset "A changed latest bath receipt cannot become earlier history" begin
    cold = (; BATH..., temperature = 0)
    source = (; PAIRS..., pair_supply = (; PAIRS.pair_supply..., velocity = (0, 0, 0)))
    photo = (; PHOTO..., photoionization = (; PHOTO.photoionization..., photon_energy = 1))
    for T in (Float32, Float64), law in (source, photo)
        make() = model(1, T; counts = (0, 0), velocity_bath = cold, source_order = ORDER, law...)
        st = step!(step!(init!(make())))
        s = snap(st)
        b = s.bath_source
        @test iszero(b.total_work) && all(iszero, b.total_momentum)
        @test st.pair_supply.born > st.pair_supply.last_born
        mktempdir() do dir
            path = joinpath(dir, "valid")
            save_checkpoint(path, st)
            original = read(path)
            impulse = (0.0, -1.0, 0.0)
            for changed in (
                (; b..., last_work = -1.0, total_work = -1.0),
                (; b..., last_momentum = impulse, total_momentum = impulse),
            )
                for t in (st, load_checkpoint!(make(), path))
                    t.bath = changed
                    @test_throws ArgumentError save_checkpoint(path, t)
                    @test_throws ArgumentError step!(t; dt = 0)
                    @test_throws ArgumentError step!(t)
                    t.bath = b
                    @test isequal(snap(t), s)
                end
            end
            @test read(path) == original
            @test isequal(snap(step!(st)), snap(step!(load_checkpoint!(make(), path))))
        end
    end
end

function birth_first(D, T, law, bath)
    make(counts) =
        init!(model(D, T; counts, velocity_bath = bath, source_order = BIRTH_FIRST, law...))
    live = make((2, 3))
    opening = snap(live)
    @test opening.schema === (law === PAIRS ? 16 : 17)
    @test opening.bath_opening === nothing
    @test isequal(snap(step!(live; dt = 0)), opening)
    issued = snap(step!(init!(model(D, T; law...))))
    relaxed = snap(step!(init!(model(D, T; velocity_bath = bath))))
    s = snap(step!(live))
    @test isequal(issued.fields, s.fields) && isequal(relaxed.fields, s.fields)
    @test !all(a -> all(iszero, a), s.fields.E)
    @test isequal(issued.offsets, s.offsets)
    if law === PAIRS
        @test isequal(issued.pair_source, s.pair_source)
    else
        @test isequal(issued.photo_source, s.photo_source)
    end
    # Measure exact changes between rounded states, including each
    # newborn. The source receipt uses the velocity before the bath.
    Q = Rational{BigInt}
    change = zeros(Q, 4)
    for (i, p) in enumerate(s.species)
        raw, prefix = issued.species[i], relaxed.species[i]
        n = length(prefix.weight)
        @test length(p.weight) > n
        @test isequal((p.x, p.weight, p.id, p.tag), (raw.x, raw.weight, raw.id, raw.tag))
        @test all(d -> isequal(p.v[d][1:n], prefix.v[d]), 1:3)
        if iszero(bath.frequency[i])
            @test all(isempty, s.bath_opening[i])
            @test isequal(p.v, raw.v)
        else
            @test isequal(s.bath_opening[i], raw.v)
            @test any(d -> p.v[d][n+1:end] != raw.v[d][n+1:end], 1:3)
        end
        for d = 1:3, k in eachindex(p.id)
            mass = Q(p.m) * Q(p.weight[k])
            a, b = Q(raw.v[d][k]), Q(p.v[d][k])
            change[1] += mass * (b^2 - a^2) / 2
            change[d+1] += mass * (b - a)
        end
    end
    b = cuda_electrostatic_host_diagnostics(live).bath_source
    @test b === s.bath_source
    @test maximum(abs, Float64.(change) .- (b.last_work, b.last_momentum...)) <= 512eps(Float64)
    mktempdir() do directory
        raw, arc = joinpath(directory, "raw"), joinpath(directory, "archive")
        save_checkpoint(raw, live)
        archive_run(arc, live; rng_seed = 71)
        expected = snap(step!(live))
        for (read!, file) in ((load_checkpoint!, raw), (load_archive!, arc))
            dest = read!(make((0, 0)), file)
            @test isequal(snap(dest), s)
            @test isequal(snap(step!(dest)), expected)
        end
    end
end

@testset "Finite injection precedes the endpoint velocity bath" begin
    for D = 1:3, T in (Float32, Float64), law in (PAIRS, PHOTO)
        @testset "D$D $T $(first(keys(law)))" begin
            birth_first(D, T, law, BATH)
            birth_first(D, T, law, (; BATH..., frequency = (2.0, 0.0), temperature = 0))
            D == 1 && delayed_bath(T, law, BIRTH_FIRST)
            D == 2 && tamper(T, law, BIRTH_FIRST)
        end
        GC.gc()
        CUDA.reclaim()
    end
    for T in (Float32, Float64)
        # Only the second species sees a bath. Its first update fails
        # after the pair has been generated into private storage.
        source = (; PAIRS.pair_supply..., velocity = (0, 0, 4floatmin(T)))
        st = init!(
            model(
                1,
                T;
                counts = (0, 0),
                pair_supply = source,
                source_order = BIRTH_FIRST,
                velocity_bath = (; frequency = (0, 16), temperature = 0, seed = 1),
            ),
        )
        before = snap(st)
        for attempt = 1:2
            @test_throws "Cartesian electrostatic velocity bath" step!(st)
            @test isequal(snap(st), before)
        end
        st = step!(init!(model(2, T; source_order = BIRTH_FIRST, velocity_bath = BATH, PAIRS...)))
        accepted = snap(st)
        for vector in (st.motion[2].bath.before[2], st.species[2].v[2])
            original = Array(vector)
            try
                copyto!(vector, length(vector), T[original[end]+1], 1, 1)
                @test_throws ArgumentError step!(st; dt = 0)
                @test_throws ArgumentError step!(st)
            finally
                copyto!(vector, original)
            end
            @test isequal(snap(st), accepted)
        end
        @test_throws ArgumentError model(2, T; source_order = BIRTH_FIRST, PAIRS...)
        @test_throws ArgumentError model(2, T; source_order = BIRTH_FIRST, velocity_bath = BATH)
        @test_throws ArgumentError model(
            2,
            T;
            source_order = BIRTH_FIRST,
            velocity_bath = BATH,
            PAIRS...,
            PHOTO...,
        )
    end
end
