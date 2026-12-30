# The parts of the CUDA models that work without a GPU: the lengths of steps, the contents of
# checkpoints and the division of a grid between ranks. CUDA must be installed, but no test
# touches a device.
using HybridPlasmaPIC, Test, Main.TestSupport
using Random, Serialization
import CUDA
const H = HybridPlasmaPIC
const E = Base.get_extension(H, :HybridPlasmaPICCUDAExt)
include("support/cuda_hybrid.jl")
include("support/source_clock_checks.jl")

@testset "The extension serves CUDA arrays" begin
    @test extension_dependency_module(Val(:cuda)) === CUDA
    @test E._ResidentCUDAHybrid <: CUDAHybridStepper
    @test !E._cuda_fft_handle_active(zero(CUDA.cuFFT.cufftHandle))
    @test E._cuda_fft_handle_active(one(CUDA.cuFFT.cufftHandle))
    slabs = E._ResidentCUDAMPIES
    @test slabs <: CUDAMPIElectrostaticStepper
    @test hasmethod(cuda_mpi_electrostatic_rebalance!, Tuple{slabs{Nothing}})
    cuda = GPUAwareMPIStatus(true, true, false, :test, "CUDA capability")
    rocm = GPUAwareMPIStatus(true, false, true, :test, "ROCm capability")
    matrix = CUDA.CuArray{Float32,2}
    @test H._mpi_direct_device_array(matrix, cuda)
    @test !H._mpi_direct_device_array(matrix, rocm)
    @test !H._mpi_direct_device_array(SubArray{Float32,2,<:matrix}, cuda)
end

# The CPU can fall back to per-particle arithmetic when a batch fails. The
# resident solver must admit the entire batch. Check the same certificates
# with the serial solver's fields before relying on the GPU comparison.
function check_native_step!(st, hosts, dt, NB)
    half = dt / 2
    prime = st.step[] == 0
    kick = prime ? dt : st.last_dt[] / 2 + half
    common = H._particle_electric_field(st)
    for (s, ps) in enumerate(hosts)
        electric = H._population_field(st, common, s)
        Ep = gather_vector!(map(similar, ps.v), electric, ps, st.g, st.shape)
        Bp = gather_vector!(map(similar, ps.v), st.fields.B, ps, st.g, st.shape)
        factor = H._validated_boris_factor(ps)
        v, indices = map(copy, ps.v), eachindex(ps.weight)
        if prime
            hq = half * factor.qm
            scales = H._euler_batch_scales(v, Ep, Bp, hq, indices, Float64)
            @test H._euler_batch_certificate(half, factor, hq, scales...)
            H._prime_leapfrog!(v, Ep, Bp, factor, half, length(indices))
        end
        hk = factor.qm * kick / 2
        scales = H._boris_batch_scales(v, Ep, Bp, hk, indices)
        admitted, bound = H._boris_batch_admission(hk, factor, kick, scales...)
        @test admitted
        @test H._coordinate_batch_certified(maximum(abs, ps.x[1]; init = 0.0), dt, bound)
    end
    step!(st, hosts, dt; NB)
    # The last gather of the serial step is for the predictor. Its electric
    # field precedes the final refresh, so use the retained particle samples.
    offset = 0
    for ps in hosts
        count = length(ps.weight)
        w = H._hybrid_particle_workspace(st, (offset+1):(offset+count))
        factor = H._validated_boris_factor(ps)
        hq = half * factor.qm
        scales = H._euler_batch_scales(ps.v, w.Ep, w.Bp, hq, 1:count, Float64)
        @test H._euler_batch_certificate(half, factor, hq, scales...)
        offset += count
    end
end

@testset "Native kicks on the serial trajectory, $(case[1:3])" for case in CASES
    closure, n, shape, coefficients, NB, steps = case
    serial, hosts = serial_case(n, closure, shape, coefficients)
    for dt in (steps..., DT) # Include the step after restoring each file.
        check_native_step!(serial, hosts, dt, NB)
    end
end

@testset "Lengths of a step" begin
    @test E._ch_duration(-0.0, DT) == 0
    @test E._ch_duration(DT / 2) == DT / 2
    @test E._ch_fixed_step(3DT / 4, 2) == (3DT / 4, 2)
    # The first kick spans one step, and later ones the halves of two steps.
    @test E._ch_kick_interval(false, DT, DT / 2) == DT / 2
    @test E._ch_kick_interval(true, DT, DT / 2) == 3DT / 4
    @test E._ch_phase(true, false, 0.0, 0, 0.0) === nothing
    @test E._ch_phase(true, true, 1.5DT, 2, DT / 2) === nothing
    # A tiny opening time can round away on the second step. By contrast,
    # adding DT to any smaller time cannot reach 2^50.
    @test E._ch_phase(true, true, DT, 2, DT) === nothing
    for T in (Float32, Float64), nb in (1, 3, 16, 103)
        tiny = floatmin(T)
        h = 12nb * tiny
        @test_throws "RK4 clock" E._ch_rk4_clock(h + 2tiny, 2, h, nb)
        @test_throws "RK4 interval" E._ch_rk4_clock(2tiny, 1, 2tiny, nb)
        @test E._ch_rk4_clock(h, 1, h, nb) === nothing
        @test E._ch_rk4_clock(one(T), 2, one(T), nb) === nothing
        first_step = E._ch_rk4_minimum(T, 1, nb)
        @test first_step / nb / 6 >= tiny && prevfloat(first_step) / nb / 6 < tiny
        @test E._ch_rk4_clock(first_step + h, 2, h, nb) === nothing
        @test E._ch_rk4_clock(4h, 4, h, nb) === nothing
        @test_throws "RK4 clock" E._ch_rk4_clock(2h, 4, h, nb)
    end
    @test prevfloat(2.0^50) + DT < 2.0^50
    phase(primed, time, step, last; start = true, options...) =
        () -> E._ch_phase(start, primed, time, step, last; options...)
    advanced = "advanced phase requires"
    check_inputs(
        "must be finite and nonnegative" => () -> E._ch_duration(-DT),
        "requires its fixed saved dt" => () -> E._ch_duration(DT / 2, DT),
        "dt must be positive normal" => () -> E._ch_duration(5e-324),
        "dt/2 must be positive normal" => () -> E._ch_fixed_step(floatmin(Float64), 2),
        "dt/NB/6 must be positive normal" => () -> E._ch_fixed_step(8floatmin(Float64), 2),
        "NB must be a positive Int" => () -> E._ch_fixed_step(DT, 0),
        "phase has incorrect scalar types" => phase(true, 1.0f0, 1, DT),
        "is not initialized" => phase(false, 0.0, 0, 0.0; start = false),
        "time/count must be finite" => phase(true, Inf, 1, DT),
        "count zero requires unprimed" => phase(true, 0.0, 0, 0.0),
        advanced => phase(false, DT, 1, DT),
        advanced => phase(true, DT, 1, DT; start = false, ready = false),
        advanced => phase(true, DT / 4, 2, DT / 2),
        advanced => phase(true, DT, 2, 0.0),
        advanced => phase(true, DT, 2, floatmin(Float64)),
        "cannot reach its clock" => phase(true, 2.0^50, 2, DT),
        "cannot reach its clock" => phase(true, 16floatmin(Float64), 2, 16floatmin(Float64)),
    )
end

@testset "Coulomb events must fit both the closing and the earlier intervals" begin
    law = (seed = 23, u_floor = 1 / 8, coulomb_log = 2π, epsilon0 = 1, weight_to_number = 1)
    species = [(q = 1.0, m = 1.0, weight = [1.0])]
    cfg = E._ces_coulomb_configuration(law, DT, species, 0.5)
    empty = E._ces_zero_coulomb(zero(UInt64), cfg)
    for step in (1, 2)
        phase = (; empty..., pair_events = step == 1 ? 1 : 0, total_pair_events = 1)
        @test E._ces_validate_coulomb(cfg, empty, step, species, 8) === nothing
        @test_throws "self Coulomb counts" E._ces_validate_coulomb(cfg, phase, step, species, 8)
    end

    # One cell may use three from the first population and one from the
    # second, another cell the opposite. Cyclic reuse then permits six pairs.
    populations = [(q = q, m = 1.0, weight = ones(4)) for q in (1.0, -1.0)]
    for (pairing, cap) in ((:matched, 4), (:reuse, 6))
        cross = (; species = (1, 2), gcoeff = 1, pairing)
        law = (; seed = 7, u_floor = 1 / 8, gcoeff = 0, cross)
        cfg = E._ces_coulomb_configuration(law, DT, populations, 0.5)
        empty = E._ces_zero_coulomb(zero(UInt64), cfg)
        for (last, earlier) in ((cap, cap), (cap + 1, 0), (0, cap + 1))
            counts = (; empty.cross..., pair_events = last, total_pair_events = last + earlier)
            phase = (; empty..., cross = counts)
            if max(last, earlier) <= cap
                @test E._ces_validate_coulomb(cfg, phase, 2, populations, 2) === nothing
            else
                @test_throws "cross Coulomb counts" E._ces_validate_coulomb(
                    cfg,
                    phase,
                    2,
                    populations,
                    2,
                )
            end
        end
    end
end

@testset "Long two-cell histories retain the self-pair cost of a missing visit" begin
    rows = [(q = q, m = 1.0, weight = ones(2)) for q in (1.0, -1.0)]
    for pairing in (:matched, :reuse)
        cross = (; species = (1, 2), gcoeff = 1, pairing)
        law = (; seed = 7, u_floor = 1 / 8, gcoeff = 1, cross)
        cfg = E._ces_coulomb_configuration(law, DT, rows, 0.5)
        empty = E._ces_zero_coulomb(zero(UInt64), cfg)
        # Exhaust all assignments of two rows per species to two cells.
        # The closing interval splits both populations between the cells.
        choices = Set{Tuple{Int,Int}}()
        for a = 0:2, b = 0:2
            count(x, y) = iszero(x * y) ? 0 : pairing === :matched ? min(x, y) : max(x, y)
            push!(choices, ((a != 1) + (b != 1), count(a, b) + count(2 - a, 2 - b)))
        end
        histories = Set([(0, 0)])
        for k = 1:8
            histories = Set(x .+ y for x in histories for y in choices)
            k in (5, 8) || continue
            for events = 0:2k, visits = 0:2k
                counts = (; empty.cross..., pair_events = 2, total_pair_events = visits + 2)
                phase = (; empty..., total_pair_events = events, cross = counts)
                if (events, visits) in histories
                    @test E._ces_validate_coulomb(cfg, phase, k + 1, rows, 2) === nothing
                else
                    @test_throws "cross Coulomb counts" E._ces_validate_coulomb(
                        cfg,
                        phase,
                        k + 1,
                        rows,
                        2,
                    )
                end
            end
        end
    end
end

const MODEL = HybridModel(IsothermalElectrons(1 / 16))
@testset "Resident fixed steps use the accumulated clock" begin
    dt = 0.1
    time = foldl(+, fill(dt, 6); init = 0.0)
    @test time != 6dt
    @test E._ces_phase(true, 0.0, 0, 0.0, dt) === nothing
    @test E._ces_phase(true, time, 6, dt, dt) === nothing
    @test_throws "fixed step history" E._ces_phase(true, 6dt, 6, dt, dt)
    @test_throws "fixed step history" E._ces_phase(true, 1.0, 1, 0.25, 0.25)
    @test_throws ArgumentError E._ces_phase(true, time, 6, dt / 2, dt)
end

@testset "Models" begin
    @test E._ch_model(MODEL) === nothing
    refused(closure; options...) = () -> E._ch_model(HybridModel(closure; options...))
    electrons = MODEL.closure
    check_inputs(
        "Te must be zero or positive normal" => refused(IsothermalElectrons(5e-324)),
        "require represented gamma = 2" => refused(PolytropicElectrons(1.0, 1.0, 5 / 3)),
        "pe0 must be zero or positive normal" => refused(PolytropicElectrons(5e-324, 1.0, 2.0)),
        "nfloor must be positive normal" => refused(electrons; nfloor = 5e-324),
        "η and ηH must be zero" => refused(electrons; η = 5e-324),
        "requires de2 = 0" => refused(electrons; de2 = 1),
    )
end

# What the reader of a checkpoint needs to know about the model that takes it.
function destination(shape; model = MODEL, dt = DT)
    metadata = H.SpectralOperators._fourier_metadata((4,), (4.0,))
    g = (n = (4,), L = (4.0,), dx = metadata.dx, gain = maximum(abs, metadata.kvec[1]), metadata)
    scalars = [(1.0, 1.0)]
    configuration = E._ch_configuration(g, model, dt, 2, scalars, shape)
    return (; shape, configuration, g, dt, species = [nothing], scalars, model)
end

"The content of a checkpoint after two steps, of which the last one has the length `last`."
function record(st, schema; last = DT, time = 2DT, step = 2)
    zeros3() = (zeros(4), zeros(4), zeros(4))
    names = (:julia, :cuda, :cufft, :spectraloperators, :device_name, :device_capability)
    ions = (
        x = ([0.5, 1.5, 2.5, 3.5],),
        v = zeros3(),
        weight = ones(4),
        id = UInt64[1, 2, 3, 4],
        tag = zeros(UInt32, 4),
        q = 1.0,
        m = 1.0,
    )
    fields = (
        n = ones(4),
        ui = zeros3(),
        B = (fill(0.5, 4), zeros(4), zeros(4)),
        E = zeros3(),
        J = zeros3(),
        pe = fill(1 / 16, 4),
        gradp = (zeros(4),),
        ninv = ones(4),
    )
    saved = (;
        integrator = :cuda_hybrid_d1,
        schema,
        policy = E._CH_POLICY,
        configuration = deepcopy(st.configuration),
        metadata = deepcopy(st.g.metadata),
        initialized = true,
        primed = step > 0,
        time,
        step,
        last_dt = last,
        interval_policy = :variable_leapfrog_average_kick,
        velocity_phase = step == 0 ? :loaded_integer : :integer_fields_half_velocity,
        velocity_offset = step == 0 ? 0.0 : -last / 2,
        species = [ions],
        fields,
        floor_count = 0,
        runtime = NamedTuple{names}(ntuple(_ -> "host", 6)),
    )
    # The first files belong to steps of one length.
    return schema > 2 ? saved : Base.structdiff(saved, (; interval_policy = 0))
end

const SCHEMAS = ((CIC(), 1, 3), (TSC(), 2, 4))
@testset "Thermal schemas follow the detached destination policy" for (shape, _, base) in SCHEMAS
    d = destination(shape)
    model = HybridModel(CONDUCTING)
    for spectral in (false, true)
        configuration = E._ch_configuration(d.g, model, d.dt, 2, d.scalars, shape, spectral)
        @test E._ch_schema((; shape, configuration, model)) == base + (spectral ? 12 : 8)
    end
end

@testset "Checkpoints of the hybrid model, $shape" for (shape, old, new) in SCHEMAS
    st = destination(shape)
    accepts(saved) = E._ch_host_state(saved, st) === nothing
    @test accepts(record(st, old))
    @test accepts(record(st, new; last = DT / 2, time = DT / 2, step = 1))
    @test accepts(record(st, new; last = DT / 2, time = 1.5DT))
    @test accepts(record(st, new; last = 0.0, time = 0.0, step = 0))
    reads(saved) = () -> E._ch_host_state(saved, st)
    current = record(st, new)
    check_inputs(
        "has unsupported keys" => reads(Dict(:schema => new)),
        "unsupported CUDA hybrid checkpoint family" => reads((; current..., schema = old)),
        "unsupported CUDA hybrid checkpoint family" => reads((; current..., schema = 7 - new)),
        "unsupported CUDA hybrid checkpoint family" => reads((; record(st, old)..., schema = new)),
        "unsupported CUDA hybrid checkpoint interval" =>
            reads((; current..., interval_policy = :fixed)),
        "fixed configuration must match" => reads((; current..., configuration = (;))),
        "Fourier metadata must match" => reads((; current..., metadata = (;))),
        "advanced phase requires" => reads(record(st, new; time = DT / 2)),
        "velocity phase is inconsistent" => reads((; current..., velocity_offset = -DT)),
        "must equal its fixed dt" => reads(record(st, old; last = DT / 2)),
        "first step must start at time zero" => reads(record(st, new; step = 1, time = 2DT)),
    )

    # Rounding after each of ten additions differs from rounding the product once.
    dt = 0.1
    fixed = destination(shape; dt)
    time = foldl(+, fill(dt, 10); init = 0.0)
    @test time != 10dt
    saved = record(fixed, old; last = dt, time, step = 10)
    @test E._ch_host_state(saved, fixed) === nothing
    @test_throws "fixed step history" E._ch_host_state((; saved..., time = 10dt), fixed)
end

@testset "Carried pressure and axial current, $shape" for (shape, old, new) in SCHEMAS
    density = [0.5, 1.0, 2.0, 4.0]
    quadratic = HybridModel(PolytropicElectrons(0.5, 2.0, 2.0))
    for (model, schema, pressure) in (
        (MODEL, old, density ./ 16),
        (MODEL, new, density ./ 16),
        (quadratic, new + 2, 0.5 .* (density ./ 2) .^ 2),
    )
        st = destination(shape; model)
        base = record(st, schema)
        fields = (; base.fields..., n = density, pe = pressure, ninv = 1 ./ density)
        saved = (; base..., fields)
        @test E._ch_host_state(saved, st) === nothing
        for name in (:pe, :ninv)
            wrong = deepcopy(saved)
            values = getproperty(wrong.fields, name)
            values[end] = nextfloat(values[end])
            @test_throws "pressure or reciprocal differs at cell 4" E._ch_host_state(wrong, st)
        end
        wrong = deepcopy(saved)
        wrong.fields.J[1][end] = 1.0
        @test_throws "Jx must vanish" E._ch_host_state(wrong, st)
    end
end

@testset "Positive shares of the resistive force" begin
    share(ratio, n, total) = E._ch_friction_share(ratio, n, total, H._DefaultScalarOps())
    @test share(0.5, 3.0, 2.0) == (0.75, true)
    tiny = floatmin(Float64)
    @test share(tiny, 1.0, 1.0) == (tiny, true)
    @test share(tiny, 2.0^-60, 2.0^-60) == (0.0, false)
    # The exact numerator is 1.5 times the least subnormal. It rounds to
    # twice that value and division would silently inflate the share by 1/3.
    @test share(1.5tiny, 2.0^-52, 2.0^-52) == (2tiny, false)
end

@testset "The friction of two species belongs to their checkpoint" begin
    base = destination(CIC())
    scalars, model = [(1.0, 1.0), (2.0, 4.0)], HybridModel(MODEL.closure; η = 1 / 16)
    configuration = E._ch_configuration(base.g, model, DT, 2, scalars, CIC())
    st = (; base..., scalars, model, configuration, species = [nothing, nothing])
    start = record(st, 7; last = 0.0, time = 0.0, step = 0)
    species = [only(start.species), (; deepcopy(only(start.species))..., q = 2.0, m = 4.0)]
    vector() = (zeros(4), zeros(4), zeros(4))
    friction = (field = vector(), parts = [ones(4), fill(2.0, 4)], slips = [vector(), vector()])
    saved = (; start..., species, last_dissipation = nothing, friction)
    @test E._ch_host_state(saved, st) === nothing
    config = (; configuration..., fourier = :derivative_null_v1, recoil = :direct_ideal)
    current = (; saved..., configuration = config, Eforce = vector())
    @test E._ch_host_state(current, st) === nothing
    for bad in (
        (; saved..., configuration = config),
        (; current..., configuration),
        (; current..., configuration = Base.structdiff(config, (; fourier = nothing))),
        (; current..., configuration = (; config..., recoil = :unknown)),
        (; current..., Eforce = saved.fields.E),
        (; current..., Eforce = (zeros(3), zeros(4), zeros(4))),
    )
        @test_throws ArgumentError E._ch_host_state(bad, st)
    end
    reads(changes) =
        () -> E._ch_host_state((; saved..., friction = (; friction..., changes...)), st)
    check_inputs(
        "has unsupported keys" =>
            () -> E._ch_host_state(Base.structdiff(saved, (; friction = 0)), st),
        "friction differs from its species" => reads((; parts = [ones(4)])),
        "friction differs from its species" => reads((; parts = [ones(4), zeros(4)])),
        "nonfinite or nonzero subnormal" => reads((; field = (fill(NaN, 4), zeros(4), zeros(4)))),
    )
end

# The cuts and loads of a division, from a new sum over the cells for each of them.
load(counts, lower, upper) = sum(Int128, counts[lower+1:upper]; init = Int128(0))
loads(counts, layout) = [load(counts, a, b) for (a, b) in zip([0; layout[1:end-1]], layout)]
even(n, ranks) = [r * n ÷ ranks for r = 1:ranks]
function balanced(counts, ranks, width)
    n, total = length(counts), sum(Int128, counts)
    iszero(total) && return even(n, ranks)
    layout = Int[]
    for k = 1:ranks-1
        cut = findfirst(c -> ranks * load(counts, 0, c) >= k * total, 1:n)
        lowest = width + (isempty(layout) ? 0 : last(layout))
        push!(layout, clamp(cut, lowest, n - (ranks - k) * width))
    end
    return [layout; n]
end

@testset "Division of the cells between ranks" begin
    rng = Xoshiro(4)
    for trial = 1:60
        ranks, width = rand(rng, 2:6), rand(rng, 1:2)
        n = rand(rng, ranks*width:24)
        # All particles are in one cell, or none exist, or they are anywhere.
        counts = zeros(Int64, n)
        trial % 3 == 1 && (counts[rand(rng, 1:n)] = 100)
        trial % 3 == 2 && rand!(rng, counts, 0:9)
        layout = E._dcp_balanced_layout(counts, ranks, width)
        current = E._dcp_uniform_layout(n, ranks)
        @test layout == balanced(counts, ranks, width)
        @test current == even(n, ranks)
        @test E._dcp_check_layout(layout, n, ranks, width) === nothing
        @test E._dcp_layout_widths(layout) == diff([0; layout])
        before, after = maximum(loads(counts, current)), maximum(loads(counts, layout))
        adopt = after < before
        decision = E._dcp_rebalance_loads(counts, current, layout)
        @test decision == (; previous_max = before, max = after, total = sum(counts), adopt)
        for cell = 1:n
            owner = count(<(cell), layout)
            lower, upper = E._dcp_layout_bounds(layout, owner)
            @test lower <= cell <= upper
            @test E._dcp_layout_owner(layout, cell) == E._dcp_layout_rank(layout, cell) == owner
        end
        # The common cells of an old and a new slab, with their offsets in both.
        old, new = E._dcp_layout_bounds(current, 0), E._dcp_layout_bounds(layout, 1)
        common = intersect(old[1]:old[2], new[1]:new[2])
        offsets = isempty(common) ? (0, 0) : first(common) .- (old[1], new[1])
        @test E._dcp_restart_overlap(old, new) == (length(common), offsets...)
    end
    divide(counts, ranks, width) = () -> E._dcp_balanced_layout(Int64.(counts), ranks, width)
    check(layout, ranks, width) = () -> E._dcp_check_layout(layout, 8, ranks, width)
    check_inputs(
        "needs the minimum width" => divide(ones(5), 3, 2),
        "occupancy is negative" => divide([1, -1, 2, 0], 2, 1),
        "overflow" => divide(fill(typemax(Int64), 4), 2, 1),
        "needs one Int upper cell per rank" => check(Int32[3, 8], 2, 1),
        "must increase strictly" => check([3, 3, 8], 3, 1),
        "must increase strictly" => check([typemin(Int), 8], 2, 1),
        "is too thin" => check([1, 8], 2, 2),
        "must end at the last grid cell" => check([3, 7], 2, 1),
    )
end

# The first files have no list of the cells of each rank, which were divided evenly.
@testset "First files of the slab model, schema $schema" for (schema, shape, migration) in (
    (1, CIC(), :neighbor),
    (2, CIC(), :arbitrary),
    (3, TSC(), :neighbor),
    (4, TSC(), :arbitrary),
)
    phase = (initialized = true, time = 0.25, step = 2, last_dt = 0.125)
    ps = ParticleSet{1,Float64}(1; q = -1.0, m = 1.0)
    configuration =
        E._dcp_seed_config((10,), (10.0,), [ps], phase.last_dt, 0.0, 2, migration, shape, nothing)
    in_directory() do base
        generation = "cuda-slab-es-first"
        directory = mkdir(joinpath(base, generation))
        sha256 = UInt8[]
        for rank = 0:1
            owned = (5rank + 1, 5rank + 5)
            ps.x[1][1], ps.id[1] = 5rank + 0.5, rank + 1
            cells = collect(Float64, owned[1]:owned[2])
            shard = (;
                integrator = :cuda_mpi_slab_es_d1,
                schema,
                configuration,
                rank,
                owned,
                phase,
                fields = (rho = cells, Ex = -cells),
                species = [H._checkpoint_particle_state(ps)],
                transfer = (0, 0),
                device_uuid = "device $rank",
            )
            migration == :arbitrary && (shard = (; shard..., winding = (0.0, 0.0)))
            path = joinpath(directory, "rank-$rank.jls")
            serialize(path, shard)
            append!(sha256, E._dcp_digest(path))
        end
        integrator = :cuda_mpi_slab_es_manifest
        manifest = (; integrator, schema, configuration, phase, generation, sha256)
        # Three ranks take the files of two.
        target = (; configuration = (; configuration..., ranks = 3), size = 3, layout = [3, 7, 10])
        saved = E._dcp_manifest(manifest, target; repartition = true)
        @test saved == [5, 10]
        for rank = 0:1
            owned = E._dcp_layout_bounds(saved, rank)
            shard = E._dcp_read_shard(base, manifest, rank, owned)
            @test only(shard.species).id == [rank + 1]
            @test shard.fields.rho == owned[1]:owned[2]
        end
        mixed = (; manifest..., layout = saved)
        changed = (; manifest..., sha256 = [~sha256[1]; sha256[2:end]])
        check_inputs(
            "requires its exact saved rank count" => () -> E._dcp_manifest(manifest, target),
            "schema or configuration type differs" =>
                () -> E._dcp_manifest(mixed, target; repartition = true),
            "checksum differs" => () -> E._dcp_read_shard(base, changed, 0, (1, 5)),
            "ownership or phase differs" => () -> E._dcp_read_shard(base, manifest, 0, (1, 3)),
        )
    end
end

@testset "Binary changes of the periodic implicit Yee interval" begin
    function config(dt, dx, c, species)
        factors = E._ciy_coefficients(dt, dx, c, species)
        return (; n = 8, dx, c, species, variable_dt = true, factors...),
        E._ciy_courant(8, dx, dt, c)
    end
    species = ((-2.0, 3.0), (0.0, 0.7), (0.25, 1.1))
    cfg, reference = config(1 / 1024, 0.75, 1.25, species)
    for shift in (-960, -4, -1, 0, 1, 3, 470)
        h = ldexp(cfg.dt, shift)
        original = E._ciy_factors(cfg, h)
        @test E._ciy_scaled_factors(cfg, h, reference) === original
        @test E._ciy_factors(cfg, h, reference) === original
        for nearby in (prevfloat(h), nextfloat(h))
            @test E._ciy_scaled_factors(cfg, nearby, reference) === nothing
            @test E._ciy_factors(cfg, nearby, reference) === E._ciy_factors(cfg, nearby)
        end
    end
    ordinary, unit = config(1.0, 1.0, 1.0, ((0.5, 1.0),))
    small = 2floatmin()
    lower, edge = config(small, 1.0, 1.0, ordinary.species)
    @test E._ciy_scaled_factors(ordinary, small, unit) === nothing
    @test E._ciy_scaled_factors(lower, 1.0, edge) === nothing
    @test E._ciy_factors(ordinary, small, unit).kicks == (floatmin(),)
    @test E._ciy_factors(lower, 1.0, edge) === E._ciy_factors(ordinary, 1.0)
    for h in (floatmin(), ldexp(1.0, 512))
        @test_throws ArgumentError E._ciy_factors(ordinary, h)
        @test_throws ArgumentError E._ciy_factors(ordinary, h, unit)
    end
end
