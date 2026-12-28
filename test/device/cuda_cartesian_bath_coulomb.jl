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

const H = 1 / 64
const WARM = (frequency = (4, 0), temperature = 3 / 8, seed = 871)
const COLD = (frequency = (4, 8), temperature = 0, seed = 871)
const SELF = (gcoeff = (0.5, 0.0), u_floor = 1 / 8, seed = 871)
const BOTH = (; SELF..., cross = (; species = (1, 2), gcoeff = 0.25, pairing = :reuse))
const ORDER = :bath_then_coulomb

function packet(D, T; charged = true, empty = false, weighted = false)
    return map(1:2) do s
        ps = ParticleSet{D,T}(empty ? 0 : 6 - s; q = charged ? T(2s - 3) : zero(T), m = T(s))
        for j in eachindex(ps.weight)
            ps.weight[j] = weighted ? T(j) / 8 : T(1 / 8)
            ps.id[j] = 10s + j
            for d = 1:D
                ps.x[d][j] = T(j > 3) + T(0.375) + T(d - 1) / 32
            end
            for d = 1:3
                ps.v[d][j] = T(mod(j + 2d + s, 9) - 4) / 8
            end
        end
        ps
    end
end

function solver(
    rows::Vector{<:ParticleSet{D,T}};
    shape = NGP(),
    signed = false,
    cells = 5,
    kwargs...,
) where {D,T}
    return cuda_electrostatic_stepper(
        ntuple(_ -> cells, D),
        ntuple(_ -> T(cells), D),
        map(resident, rows);
        shape,
        dt = H,
        charge_sum = signed ? :signed_bins : nothing,
        kwargs...,
    )
end

# Two cells per axis have only constant and Nyquist modes. This gives
# zero field for charged markers even when the weights or counts differ.
function split_control(D, T, bath, collision; weighted = false)
    rows = packet(D, T; weighted)
    make() =
        solver(rows; cells = 2, velocity_bath = bath, coulomb = collision, source_order = ORDER)
    stage = snapshot(step!(init!(solver(rows; cells = 2, velocity_bath = bath))))
    intermediate_rows = deepcopy(rows)
    for (ps, after) in zip(intermediate_rows, stage.species)
        foreach(copyto!, ps.v, after.v)
        foreach(copyto!, ps.x, after.x)
    end
    isolated = snapshot(step!(init!(solver(intermediate_rows; cells = 2, coulomb = collision))))
    st = init!(make())
    start = snapshot(st)
    @test start.schema === 10 && start.configuration.source_order === ORDER
    @test start.bath_opening === nothing
    @test isequal(snapshot(step!(st; dt = 0)), start)
    s = snapshot(step!(st))
    @test all(a -> all(iszero, a), stage.fields.E) && all(a -> all(iszero, a), isolated.fields.E)
    @test isequal(s.bath_source, stage.bath_source)
    @test isequal(s.bath_opening, stage.bath_opening)
    @test isequal(s.coulomb_source, isolated.coulomb_source)
    for (i, ps) in enumerate(s.species)
        @test isequal(ps.x, stage.species[i].x)
        @test isequal(
            map(v -> floor.(Int, v), ps.x),
            map(v -> floor.(Int, v), isolated.species[i].x),
        )
        @test isequal(ps.v, isolated.species[i].v)
        intermediate = something(s.coulomb_source.before[i], ps.v)
        @test isequal(intermediate, stage.species[i].v)
        if iszero(bath.temperature)
            @test intermediate == map(v -> T.(exp(-bath.frequency[i] * H) .* v), rows[i].v)
        end
    end
    report = cuda_electrostatic_host_diagnostics(st)
    @test report.bath_source === s.bath_source
    @test report.coulomb_source.pair_events > 0
    k = HybridPlasmaPIC._kinetic_energy_rational
    p = HybridPlasmaPIC._momentum_rational
    @test report.coulomb_source.last_exact_work == k(s.species) - k(stage.species)
    @test report.coulomb_source.last_exact_momentum == map(-, p(s.species), p(stage.species))
    @test s.bath_source.last_work ≈ Float64(k(stage.species) - k(rows)) atol = 16eps(Float64)
    for (measured, expected) in zip(s.bath_source.last_momentum, map(-, p(stage.species), p(rows)))
        @test measured ≈ Float64(expected) atol = 16eps(Float64)
    end
    @test isequal(snapshot(step!(st)), snapshot(step!(step!(init!(make())))))
    again = snapshot(init!(st))
    @test again.bath_source.epoch === again.coulomb_source.phase.transfer.epoch === UInt64(1)
    @test again.bath_opening === nothing && again.step == 0
end

function charged_history(D, T, shape)
    rows = packet(D, T; charged = true)
    make() = solver(
        rows;
        shape,
        signed = true,
        velocity_bath = WARM,
        coulomb = BOTH,
        source_order = ORDER,
    )
    bath = init!(solver(rows; shape, signed = true, velocity_bath = WARM))
    st = init!(make())
    mktempdir() do dir
        raw = joinpath(dir, "sample")
        archive = joinpath(dir, "archive")
        save_checkpoint(raw, st)
        @test isequal(snapshot(load_checkpoint!(make(), raw)), snapshot(st))
        s = snapshot(step!(st))
        one = snapshot(step!(bath))
        @test s.schema === 11
        @test any(!iszero, s.fields.E[1])
        @test isequal(s.fields, one.fields) && isequal(s.offsets, one.offsets)
        @test isequal(s.bath_source, one.bath_source)
        @test isequal(s.bath_opening, one.bath_opening)
        @test isequal(s.coulomb_source.before, map(ps -> ps.v, one.species))
        @test s.coulomb_source.phase.cross.pair_events > 0
        step!(st)
        s = snapshot(st)
        save_checkpoint(raw, st)
        archive_run(archive, st; rng_seed = 871)
        next = snapshot(step!(st))
        for (load, file) in ((load_checkpoint!, raw), (load_archive!, archive))
            restored = load(make(), file)
            @test isequal(snapshot(restored), s)
            @test isequal(snapshot(step!(restored; dt = 0)), s)
            @test isequal(snapshot(step!(restored)), next)
        end
        bad = joinpath(dir, "altered")
        for record in (
            (; s..., schema = 7),
            (; s..., configuration = (; s.configuration..., source_order = :coulomb_then_bath)),
            (; s..., bath_source = (; s.bath_source..., epoch = UInt64(1))),
        )
            serialize(bad, record)
            @test_throws ArgumentError load_checkpoint!(st, bad)
            @test isequal(snapshot(st), next)
        end
        for witness in (s.bath_opening[1], s.coulomb_source.before[1], s.species[1].v)
            old = witness[3][1]
            witness[3][1] += T(0.25)
            serialize(bad, s)
            witness[3][1] = old
            @test_throws ArgumentError load_checkpoint!(st, bad)
            @test isequal(snapshot(st), next)
        end
        # A damaged live intermediate must not replace a readable archive.
        bytes = read(archive)
        before = st.motion[1].coulomb.before[3]
        original = Array(before)
        fill!(before, T(2))
        try
            @test_throws ArgumentError archive_run(archive, st; rng_seed = 871)
        finally
            copyto!(before, original)
        end
        @test read(archive) == bytes && isequal(snapshot(st), next)
    end
end

@testset "Sequential bath and Coulomb D$D $T" for D = 1:3, T in (Float32, Float64)
    split_control(D, T, COLD, SELF)
    split_control(D, T, WARM, BOTH)
    split_control(D, T, WARM, (; BOTH..., weight_policy = :stochastic); weighted = true)
    split_control(D, T, (; WARM..., frequency = (0, 4)), SELF)
    charged_history(D, T, (CIC(), TSC(), PCS())[D])
end

@testset "Source order and late Coulomb failure" begin
    rows = packet(1, Float64)
    make(; kwargs...) = solver(rows; shape = CIC(), kwargs...)
    @test_throws ArgumentError make(; velocity_bath = WARM, coulomb = BOTH)
    @test_throws ArgumentError make(; velocity_bath = WARM, source_order = ORDER)
    @test_throws ArgumentError make(; coulomb = BOTH, source_order = ORDER)
    for extra in (
        (; source_order = :other),
        (; source_order = ORDER, relativistic_c = 8),
        (; source_order = ORDER, pair_supply = (;)),
        (; source_order = ORDER, photoionization = (;)),
    )
        @test_throws ArgumentError make(; velocity_bath = WARM, coulomb = BOTH, extra...)
    end
    for shape in (CIC(), TSC())
        st = solver(rows; shape, velocity_bath = WARM, coulomb = BOTH, source_order = ORDER)
        @test snapshot(step!(init!(st))).schema === 10
    end
    empty = solver(
        packet(2, Float32; empty = true);
        velocity_bath = COLD,
        coulomb = BOTH,
        source_order = ORDER,
    )
    @test snapshot(step!(init!(empty))).coulomb_source.phase.pair_events == 0
    # The bath and field step succeed. A very small transverse kick in
    # Float32 cannot be represented as a normal particle velocity.
    ps = ParticleSet{1,Float32}(2; q = 0, m = 1)
    ps.weight .= 1
    ps.x[1] .= 0.25
    ps.v[3] .= (4floatmin(Float32), -4floatmin(Float32))
    st = init!(
        solver(
            [ps];
            velocity_bath = (; frequency = 4, temperature = 0, seed = 1),
            coulomb = (; SELF..., gcoeff = 1e-12),
            source_order = ORDER,
        ),
    )
    start = snapshot(st)
    for _ = 1:2
        @test_throws "Coulomb pair scatter" step!(st)
        @test isequal(snapshot(st), start)
    end
end
