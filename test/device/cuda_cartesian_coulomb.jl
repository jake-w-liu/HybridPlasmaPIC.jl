using HybridPlasmaPIC, Test
using Serialization: serialize
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("NVIDIA GPU and cuFFT required")
CUDA.allowscalar(false)

resident(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
resident(ps::ParticleSet{D,T}) where {D,T} = ParticleSet{D,T}(
    map(resident, ps.x),
    map(resident, ps.v),
    resident(ps.weight),
    resident(ps.id),
    resident(ps.tag),
    ps.q,
    ps.m,
)
snapshot(st) = cuda_electrostatic_host_snapshot(st)

const H = 1 / 32
const SELF = (gcoeff = (0.5, 0.0), u_floor = 1 / 8, seed = 4242)
const CROSS = (species = (1, 2), gcoeff = 0.125)
const PHYSICAL = (
    coulomb_log = [1.5 2.0; 2.0 0.5],
    epsilon0 = 1,
    weight_to_number = 1,
    u_floor = 1 / 8,
    seed = 4242,
)

function populations(D, T; empty = false, unequal = false, weighted = false)
    rows = [
        ParticleSet{D,T}(empty ? 0 : unequal && s == 2 ? 4 : 7; q = T(2s - 3), m = T(s)) for s = 1:2
    ]
    # Three, two, one and one. The last row differs from the first
    # only in the last spatial coordinate. No row crosses a face.
    for (i, ps) in enumerate(rows), p in eachindex(ps.weight)
        ps.weight[p] = weighted ? T(1 + mod(p + i, 3)) / 8 : T(1 / 8)
        ps.id[p] = 100i + p
        for d = 1:D
            offset = p == 7 ? (d == D) : d == 1 ? (p <= 3 ? 0 : p < 6 ? 2 : 3) : 0
            ps.x[d][p] = T(offset) + T(0.375)
        end
        for d = 1:3
            ps.v[d][p] = T(mod(3p + 2d + i, 7) - 3) / 8
        end
    end
    return map(resident, rows)
end

function model(
    D,
    T,
    shape,
    coulomb;
    empty = false,
    unequal = false,
    signed = true,
    weighted = false,
    kwargs...,
)
    rows = populations(D, T; empty, unequal, weighted)
    n = ntuple(d -> 5 - d, D)
    return cuda_electrostatic_stepper(
        n,
        map(T, n),
        rows;
        dt = H,
        shape,
        coulomb,
        charge_sum = signed ? :signed_bins : nothing,
        kwargs...,
    )
end

function exact_transfer(s)
    Q = Rational{BigInt}
    k = zero(Q)
    momentum = ntuple(_ -> zero(Q), 3)
    for (ps, old) in zip(s.species, s.coulomb_source.before)
        old === nothing && continue
        for j in eachindex(ps.weight), d = 1:3
            mass = Q(ps.m) * Q(ps.weight[j])
            a, b = Q(old[d][j]), Q(ps.v[d][j])
            k += mass * (b^2 - a^2) / 2
            momentum = Base.setindex(momentum, momentum[d] + mass * (b - a), d)
        end
    end
    return k, momentum
end

function check_source(D, T, shape, cfg; signed = true, weighted = false, unequal = false)
    make(c = cfg; kwargs...) = model(D, T, shape, c; signed, weighted, unequal, kwargs...)
    st = init!(make())
    initial = snapshot(st)
    @test initial.schema === (signed ? 7 : 6)
    @test initial.coulomb_source.phase.transfer.epoch === UInt64(0)
    @test isequal(snapshot(step!(st; dt = 0)), initial)
    s = snapshot(step!(st))
    a, b = s.species
    opening, phase = s.coulomb_source.before, s.coulomb_source.phase
    @test opening[1] != a.v
    @test phase.triplets == (haskey(cfg, :coulomb_log) ? 2 : 1)
    @test phase.pair_events == (haskey(cfg, :coulomb_log) ? (unequal ? 7 : 8) : 4)
    if signed
        twin = snapshot(step!(init!(make(nothing))))
        @test isequal(s.fields, twin.fields)
        @test isequal(s.offsets, twin.offsets)
        for (u, v, before) in zip(s.species, twin.species, opening)
            @test isequal(u.x, v.x)
            @test isequal((u.id, u.tag, u.weight), (v.id, v.tag, v.weight))
            @test isequal(something(before, u.v), v.v)
        end
    end
    if haskey(phase, :cross)
        reuse = haskey(cfg, :coulomb_log) || get(cfg.cross, :pairing, :matched) === :reuse
        # For the unequal case only the first two cells have both species,
        # with (3,3) and (2,1) particles. Matched selects four, reuse five.
        @test phase.cross.pair_events == (!unequal ? 7 : reuse ? 5 : 4)
        @test opening[2] != b.v
    else
        @test opening[2] === nothing
        @test all(v -> v[1][6:7] == v[2][6:7], zip(a.v, opening[1]))
    end
    k, momentum = exact_transfer(s)
    report = cuda_electrostatic_host_diagnostics(st).coulomb_source
    @test k == report.last_exact_work
    @test momentum == report.last_exact_momentum
    ledgers = haskey(phase, :cross) ? (phase.transfer, phase.cross.transfer...) : (phase.transfer,)
    @test abs(sum(t -> t.last_work, ledgers) - k) <= 128eps(Float64)
    for d = 1:3
        @test abs(sum(t -> t.last_momentum[d], ledgers) - momentum[d]) <= 128eps(Float64)
    end
    if !weighted
        @test abs(k) <= 32eps(T)
        @test maximum(abs, momentum) <= 32eps(T)
    end
    mktempdir() do dir
        file, archive = joinpath(dir, "raw"), joinpath(dir, "archive")
        save_checkpoint(file, st)
        archive_run(archive, st; rng_seed = cfg.seed)
        expected = snapshot(step!(st))
        for (loader, path) in ((load_checkpoint!, file), (load_archive!, archive))
            reader = make(; empty = true)
            @test loader(reader, path) === reader
            @test isequal(snapshot(reader), s)
            next = snapshot(step!(reader))
            if signed
                @test isequal(next, expected)
            else
                @test next.step == expected.step && next.time == expected.time
                @test next.coulomb_source.phase.total_pair_events ==
                      expected.coulomb_source.phase.total_pair_events
            end
        end
    end
    reset = snapshot(init!(st))
    @test reset.coulomb_source.phase.transfer.epoch === UInt64(1)
    @test reset.coulomb_source.phase.total_pair_events == 0
end

@testset "Cartesian cell scattering and restart" begin
    check_source(2, Float32, CIC(), SELF)
    check_source(3, Float64, TSC(), PHYSICAL; unequal = true)
    check_source(2, Float32, CIC(), merge(SELF, (; cross = CROSS)); unequal = true)
    check_source(
        2,
        Float32,
        CIC(),
        merge(PHYSICAL, (; weight_policy = :stochastic));
        unequal = true,
        weighted = true,
    )
end

@testset "Closing cells in all dimensions and precisions" begin
    for (D, T, shape) in
        ((1, Float32, PCS()), (1, Float64, NGP()), (2, Float64, PCS()), (3, Float32, TSC()))
        check_source(D, T, shape, SELF)
        stochastic =
            merge(SELF, (; weight_policy = :stochastic, cross = merge(CROSS, (; pairing = :reuse))))
        check_source(D, T, shape, stochastic; signed = false, unequal = true, weighted = true)
    end
    check_source(2, Float32, CIC(), PHYSICAL; unequal = true)
    check_source(3, Float64, TSC(), merge(SELF, (; cross = CROSS)); unequal = true, signed = false)
end

@testset "Closing cells, staged refusal and configuration" for T in (Float32, Float64)
    build(cfg = SELF; kwargs...) = model(2, T, CIC(), cfg; kwargs...)
    @test_throws ArgumentError build(; relativistic_c = 8)
    @test_throws ArgumentError build(; velocity_bath = (; frequency = 1, temperature = 0, seed = 3))
    @test_throws ArgumentError build(; weighted = true)
    @test_throws ArgumentError build(merge(SELF, (; weight_policy = :random)))
    @test_throws ArgumentError build(merge(SELF, (; gcoeff = (1.0,))))
    st = init!(build())
    initial = snapshot(st)
    mktempdir() do dir
        file, archive = joinpath(dir, "raw"), joinpath(dir, "archive")
        save_checkpoint(file, st)
        @test isequal(snapshot(load_checkpoint!(build(; empty = true), file)), initial)
        s = snapshot(step!(st))
        save_checkpoint(file, st)
        archive_run(archive, st; rng_seed = SELF.seed)
        prior = read(file), read(archive)
        copyto!(st.species[1].v[2], s.species[1].v[2] .+ T(1 / 16))
        changed = snapshot(st)
        @test_throws "Coulomb velocity replay" save_checkpoint(file, st)
        @test_throws "Coulomb velocity replay" archive_run(archive, st; rng_seed = SELF.seed)
        @test isequal(snapshot(st), changed)
        @test (read(file), read(archive)) == prior
        copyto!(st.species[1].v[2], s.species[1].v[2])
        for mutation in (:before, :velocity, :alias, :weight, :receipt, :epoch, :mask)
            altered = deepcopy(s)
            src = altered.coulomb_source
            if mutation === :before
                src.before[1][1][1] += T(1 / 16)
            elseif mutation === :velocity
                altered.species[1].v[1][1] += T(1 / 16)
            elseif mutation === :alias
                src.before[1] = altered.species[1].v
            elseif mutation === :weight
                altered.species[1].weight[2] *= T(2)
            elseif mutation === :mask
                before = Any[src.before[1], deepcopy(altered.species[2].v)]
                altered = merge(altered, (; coulomb_source = merge(src, (; before))))
            else
                old = src.phase.transfer
                change =
                    mutation === :epoch ? (; epoch = old.epoch + UInt64(1)) :
                    (; last_work = 1.0, total_work = 1.0)
                phase = merge(src.phase, (; transfer = merge(old, change)))
                altered = merge(altered, (; coulomb_source = merge(src, (; phase))))
            end
            serialize(file, altered)
            @test_throws ArgumentError load_checkpoint!(st, file)
            @test isequal(snapshot(st), s)
        end
        @test isequal(snapshot(step!(load_archive!(build(), archive))), snapshot(step!(st)))
    end
end

@testset "Self counts constrain earlier cross contacts" for (T, pairing, total) in (
    (Float32, :reuse, 9),
    (Float64, :matched, 7),
)
    # Four markers per species in four cells. With both self channels
    # active, zero self pairs prove one marker of each species per cell.
    # Both pairing rules then require exactly four cross events per step.
    rows = map(1:2) do i
        ps = ParticleSet{2,T}(4; q = T(2i - 3), m = T(i))
        ps.x[1] .= T[0.25, 0.75, 0.25, 0.75]
        ps.x[2] .= T[1, 1, 3, 3]
        ps.v[3] .= T((2i - 3) / 2)
        ps.weight .= T(0.5)
        resident(ps)
    end
    cross = (; species = (1, 2), gcoeff = 2.0, pairing)
    coulomb = (; gcoeff = 1.0, u_floor = 1 / 8, seed = 17, cross)
    st = cuda_electrostatic_stepper(
        (2, 2),
        (T(1), T(4)),
        rows;
        dt = 1 / 64,
        coulomb,
        charge_sum = :signed_bins,
    )
    s = snapshot(step!(step!(init!(st))))
    src = s.coulomb_source
    phase = src.phase
    @test phase.total_pair_events == 0
    @test (phase.cross.pair_events, phase.cross.total_pair_events) == (4, 8)
    changed = (; phase.cross..., total_pair_events = total)
    bad = (; phase..., cross = changed)
    mktempdir() do dir
        file, archive = joinpath(dir, "raw"), joinpath(dir, "archive")
        serialize(file, (; s..., coulomb_source = (; src..., phase = bad)))
        @test_throws "cross Coulomb counts" load_checkpoint!(st, file)
        @test isequal(snapshot(st), s)
        archive_run(archive, st; rng_seed = coulomb.seed)
        prior = read(archive)
        st.coulomb = bad
        try
            @test_throws "cross Coulomb counts" step!(st)
            @test_throws "cross Coulomb counts" archive_run(archive, st; rng_seed = coulomb.seed)
        finally
            st.coulomb = phase
        end
        @test read(archive) == prior
        @test isequal(snapshot(st), s)
        expected = snapshot(step!(st))
        @test isequal(snapshot(step!(load_archive!(st, archive))), expected)
    end
end

@testset "Two cells with two markers on each side require even reuse counts" begin
    rows = map(1:2) do i
        ps = ParticleSet{1,Float32}(2; q = Float32(2i - 3), m = Float32(i))
        ps.x[1] .= (0.25f0, 1.25f0)
        ps.v[3] .= Float32((2i - 3) / 2)
        resident(ps)
    end
    cross = (species = (1, 2), gcoeff = 2.0, pairing = :reuse)
    coulomb = (; gcoeff = 0.0, u_floor = 1 / 8, seed = 17, cross)
    st = cuda_electrostatic_stepper(
        (2,),
        (2.0f0,),
        rows;
        dt = 1 / 64,
        coulomb,
        charge_sum = :signed_bins,
    )
    step!(init!(st))
    mktempdir() do dir
        file = joinpath(dir, "raw")
        for k = 1:2
            s = snapshot(step!(st))
            src = s.coulomb_source
            @test src.phase.cross.total_pair_events == 2(k + 1)
            # Either the two populations are segregated or two pairs
            # interact. The previous k intervals cannot have 2k-1 events.
            changed = (; src.phase.cross..., total_pair_events = 2k + 1)
            bad = (; src.phase..., cross = changed)
            serialize(file, (; s..., coulomb_source = (; src..., phase = bad)))
            @test_throws "cross Coulomb counts" load_checkpoint!(st, file)
            @test isequal(snapshot(st), s)
        end
    end
end

@testset "Complete matching and self counts" for (T, count, extra) in (
    (Float32, 2, false),
    (Float64, 3, false),
    (Float64, 3, true),
)
    # The first species occupies one cell, the other has one row in
    # the second cell. Complete matching in an earlier interval would
    # require identical per-cell occupancies. Both self counts from
    # these two species would then be even. Three extra markers can
    # supply an odd triplet count only with an odd number of events.
    function paired(; third = false, pairing = :matched, enabled = true)
        split = extra && enabled && !third
        cells = split ? 3 : 2
        rows = map(1:((third || split) ? 3 : 2)) do i
            ps = ParticleSet{1,T}(count; q = i == 1 ? -1 : 1, m = i)
            fill!(ps.x[1], T(0.25))
            i == 2 && enabled && !third && (ps.x[1][end] = T(1.25))
            i == 3 && split && (ps.x[1] .= T[0.25, 1.25, 2.25])
            ps.v[3] .= T(0.125i) .* (1:count)
            resident(ps)
        end
        cross = (; species = (1, 2), gcoeff = 0.125, pairing)
        gcoeff = enabled ? 1.0 : (1.0, 0.0)
        coulomb = (; gcoeff, u_floor = 1 / 8, seed = 89, cross)
        model = cuda_electrostatic_stepper(
            (cells,),
            (T(cells),),
            rows;
            dt = 1 / 64,
            shape = NGP(),
            coulomb,
        )
        return step!(step!(init!(model)))
    end
    st = paired()
    original = snapshot(st)
    src = original.coulomb_source
    phase = src.phase
    @test (phase.pair_events, phase.triplets) == (count == 2 ? (1, 0) : (4, 1))
    @test (phase.cross.pair_events, phase.cross.total_pair_events) == (count - 1, 2count - 2)
    change = (; phase.cross..., total_pair_events = 2count - 1)
    bad = (; phase..., cross = change)
    mktempdir() do dir
        raw, archive = joinpath(dir, "bad"), joinpath(dir, "saved")
        serialize(raw, (; original..., coulomb_source = (; src..., phase = bad)))
        archive_run(archive, st; rng_seed = 89)
        bytes = read(archive)
        @test_throws "cross Coulomb counts" load_checkpoint!(st, raw)
        @test isequal(snapshot(st), original)
        st.coulomb = bad
        try
            @test_throws "cross Coulomb counts" step!(st)
            @test_throws "cross Coulomb counts" archive_run(archive, st; rng_seed = 89)
        finally
            st.coulomb = phase
        end
        @test read(archive) == bytes
        @test isequal(snapshot(st), original)
        reader = load_archive!(paired(), archive)
        @test reader !== st
        @test isequal(snapshot(step!(reader)), snapshot(step!(st)))
        # Reuse can give count events with unequal occupancies. A third
        # active species can supply an unpaired self event or triplet.
        for control in
            (paired(; pairing = :reuse), paired(; third = true), paired(; enabled = false))
            save_checkpoint(raw, control)
            expected = snapshot(control)
            @test isequal(snapshot(load_checkpoint!(control, raw)), expected)
        end
    end
end

@testset "Cyclic visits share the self counts" for (T, triplet) in
                                                   ((Float32, false), (Float64, true))
    # The first species has the only pair or triplet. The second
    # therefore fills every cell with one row. Three visits are
    # mandatory. The same argument holds with the species exchanged.
    function cyclic(; split = false, both = true)
        rows = map(1:2) do i
            ps = ParticleSet{1,T}(3; q = 2i - 3, m = i)
            ps.x[1] .= T[0.25, 1.25, 2.25]
            if i == 1
                ps.x[1][2] = T(0.25)
                split && (ps.x[1][3] = T(1.25))
                triplet && !split && (ps.x[1][3] = T(0.25))
            elseif split
                ps.x[1][3] = T(1.25)
            end
            ps.v[3] .= T((2i - 3) / 4) .* (1:3)
            resident(ps)
        end
        coulomb = (;
            epsilon0 = 1,
            weight_to_number = 1,
            seed = 707,
            u_floor = 0.125,
            coulomb_log = [0.0625 0.5; 0.5 (both ? 0.25 : 0)],
        )
        model = cuda_electrostatic_stepper((3,), (T(3),), rows; dt = 1 / 64, shape = NGP(), coulomb)
        return step!(step!(init!(model)))
    end
    st = cyclic()
    s = snapshot(st)
    source = s.coulomb_source
    phase = source.phase
    @test (phase.pair_events, phase.triplets) == (triplet ? (3, 1) : (1, 0))
    @test (phase.cross.pair_events, phase.cross.total_pair_events) == (3, 6)
    mktempdir() do dir
        raw, archive = joinpath(dir, "raw"), joinpath(dir, "archive")
        saved = joinpath(dir, "saved")
        save_checkpoint(saved, st)
        archive_run(archive, st; rng_seed = 707)
        prior = read(archive), read(saved)
        for total in (5, 7)
            bad = (; phase..., cross = (; phase.cross..., total_pair_events = total))
            serialize(raw, (; s..., coulomb_source = (; source..., phase = bad)))
            @test_throws "cross Coulomb counts" load_checkpoint!(st, raw)
            @test isequal(snapshot(st), s)
            st.coulomb = bad
            try
                @test_throws "cross Coulomb counts" step!(st)
                @test_throws "cross Coulomb counts" save_checkpoint(saved, st)
                @test_throws "cross Coulomb counts" archive_run(archive, st; rng_seed = 707)
            finally
                st.coulomb = phase
            end
            @test (read(archive), read(saved)) == prior
            @test isequal(snapshot(st), s)
        end
        reader = load_archive!(cyclic(), archive)
        @test reader !== st
        @test isequal(snapshot(step!(reader)), snapshot(step!(st)))
        # With (2,1,0) against (1,2,0) four visits are valid. They
        # still are if one diagonal is zero and reports no self pair.
        for both in (true, false)
            control = cyclic(; split = true, both)
            other = snapshot(control)
            @test other.coulomb_source.phase.cross.total_pair_events == 8
            save_checkpoint(raw, control)
            @test isequal(snapshot(load_checkpoint!(control, raw)), other)
        end
    end
end

@testset "Cyclic visits include whole self groups" for (left, right, impossible) in (
    ([0, 0], [0], (1,)),
    ([0, 0, 0], [0, 0, 1], (4,)),
    ([0, 0, 0, 0], [0, 0, 0, 0], (5, 6)),
)
    # A pair against a singleton gives zero or two visits. A triplet
    # and a pair with one singleton cannot supply four. With only
    # ordinary pairs, visits must be even, and six visits would need
    # two common cells with at least two additional rows in each.
    rows = map(1:2) do i
        cells = i == 1 ? left : right
        ps = ParticleSet{1,Float64}(length(cells); q = 2i - 3, m = i)
        ps.x[1] .= cells .+ 0.25
        ps.v[3] .= (2i - 3) / 4 .* (1:length(cells))
        ps.weight .= 0.25
        resident(ps)
    end
    cross = (; species = (1, 2), gcoeff = 0.25, pairing = :reuse)
    coulomb = (; gcoeff = 1, u_floor = 0.125, seed = 17, cross)
    st = cuda_electrostatic_stepper((2,), (2.0,), rows; dt = 1 / 128, shape = NGP(), coulomb)
    s = snapshot(step!(step!(init!(st))))
    src = s.coulomb_source
    phase = src.phase
    @test phase.cross.total_pair_events == 2length(left)
    mktempdir() do dir
        raw, saved = joinpath(dir, "raw"), joinpath(dir, "saved")
        archive_run(saved, st; rng_seed = coulomb.seed)
        original = read(saved)
        for prior in impossible
            changed = (; phase.cross..., total_pair_events = phase.cross.pair_events + prior)
            bad = (; phase..., cross = changed)
            serialize(raw, (; s..., coulomb_source = (; src..., phase = bad)))
            @test_throws "cross Coulomb counts" load_checkpoint!(st, raw)
            @test isequal(snapshot(st), s)
            st.coulomb = bad
            try
                @test_throws "cross Coulomb counts" step!(st)
                @test_throws "cross Coulomb counts" archive_run(saved, st; rng_seed = coulomb.seed)
            finally
                st.coulomb = phase
            end
            @test read(saved) == original && isequal(snapshot(st), s)
        end
        @test isequal(snapshot(load_archive!(st, saved)), s)
    end
end

@testset "Joint cell counts across preceding intervals" for pairing in (:matched, :reuse)
    # A triplet and an ordinary pair use every row of the two populations.
    # They must occupy a single cell each. Thus each interval contributes
    # either no visits or two matched visits or three cyclic visits.
    rows = map(1:2) do i
        n = 4 - i
        ps = ParticleSet{1,Float64}(n; q = 2i - 3, m = i)
        fill!(ps.x[1], 0.375)
        ps.v[3] .= (2i - 3) / 8 .* (1:n)
        fill!(ps.weight, 0.125)
        resident(ps)
    end
    cross = (; species = (1, 2), gcoeff = 0.125, pairing)
    coulomb = (; gcoeff = 0.25, u_floor = 0.125, seed = 61, cross)
    st = cuda_electrostatic_stepper((2,), (2.0,), rows; dt = 1 / 128, shape = NGP(), coulomb)
    step!(init!(st))
    visits = pairing === :matched ? 2 : 3
    # The last two intervals exercise the arbitrary-length history check.
    for k = 1:6
        s = snapshot(step!(st))
        src = s.coulomb_source
        phase = src.phase
        @test (phase.total_pair_events, phase.total_triplets) == (4(k + 1), k + 1)
        @test phase.cross.total_pair_events == visits * (k + 1)
        mktempdir() do dir
            raw, saved = joinpath(dir, "raw"), joinpath(dir, "saved")
            archive_run(saved, st; rng_seed = coulomb.seed)
            original = read(saved)
            for prior in (true, false)
                changed = (;
                    phase.cross...,
                    pair_events = visits - !prior,
                    total_pair_events = phase.cross.total_pair_events - 1,
                )
                bad = (; phase..., cross = changed)
                serialize(raw, (; s..., coulomb_source = (; src..., phase = bad)))
                @test_throws "cross Coulomb counts" load_checkpoint!(st, raw)
                @test isequal(snapshot(st), s)
                st.coulomb = bad
                try
                    @test_throws "cross Coulomb counts" step!(st)
                    @test_throws "cross Coulomb counts" archive_run(saved, st; rng_seed = 61)
                finally
                    st.coulomb = phase
                end
                @test read(saved) == original && isequal(snapshot(st), s)
            end
            @test isequal(snapshot(load_archive!(st, saved)), s)
        end
    end
end

@testset "Each lost overlap needs a self pair in a two-row population" for pairing in
                                                                           (:matched, :reuse)
    rows = map(1:2) do i
        ps = ParticleSet{1,Float64}(2; q = 2i - 3, m = i)
        ps.x[1] .= (0.25, i == 1 ? 0.25 : 1.25)
        ps.v[3] .= (2i - 3) / 8 .* (1:2)
        fill!(ps.weight, 0.125)
        resident(ps)
    end
    cross = (; species = (1, 2), gcoeff = 0.125, pairing)
    coulomb = (; gcoeff = 0.25, u_floor = 0.125, seed = 47, cross)
    st = cuda_electrostatic_stepper((2,), (2.0,), rows; dt = 1 / 128, shape = NGP(), coulomb)
    init!(st)
    for _ = 1:6
        step!(st)
    end
    s = snapshot(st)
    src = s.coulomb_source
    phase = src.phase
    visits = pairing === :matched ? 1 : 2
    @test (phase.pair_events, phase.total_pair_events, phase.total_triplets) == (1, 6, 0)
    @test (phase.cross.pair_events, phase.cross.total_pair_events) == (visits, 6visits)
    mktempdir() do dir
        raw, saved = joinpath(dir, "raw"), joinpath(dir, "saved")
        archive_run(saved, st; rng_seed = coulomb.seed)
        original = read(saved)
        # Five prior intervals with five self pairs require at least
        # five matches or six cyclic visits. Matching also has odd parity.
        for earlier in (pairing === :matched ? (3, 6) : (4,))
            changed = (; phase.cross..., total_pair_events = visits + earlier)
            bad = (; phase..., cross = changed)
            serialize(raw, (; s..., coulomb_source = (; src..., phase = bad)))
            @test_throws "cross Coulomb counts" load_checkpoint!(st, raw)
            @test isequal(snapshot(st), s)
            st.coulomb = bad
            try
                @test_throws "cross Coulomb counts" step!(st)
                @test_throws "cross Coulomb counts" archive_run(saved, st; rng_seed = 47)
            finally
                st.coulomb = phase
            end
            @test read(saved) == original && isequal(snapshot(st), s)
        end
        @test isequal(snapshot(load_archive!(st, saved)), s)
    end
end
