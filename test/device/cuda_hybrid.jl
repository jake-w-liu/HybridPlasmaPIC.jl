# The hybrid model on an NVIDIA GPU, against the serial model, which has its own tests in
# test/integrators and test/models. Without the hardware the test fails.
using HybridPlasmaPIC, Test, Main.TestSupport
using Serialization: serialize
import CUDA
include("support/hybrid_migrations.jl")
include("support/cuda_hybrid.jl")
CUDA.functional() || error("The CUDA hybrid suite requires a working NVIDIA GPU")
CUDA.versioninfo()
CUDA.cuFFT.functional() || error("The CUDA hybrid suite requires cuFFT")
CUDA.allowscalar(false)

device(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
resident(ps) = ParticleSet{1,Float64}(
    map(device, ps.x),
    map(device, ps.v),
    device(ps.weight),
    device(ps.id),
    device(ps.tag),
    ps.q,
    ps.m,
)

function model_of(n, closure, species; coefficients = (;), B = field(n), options...)
    model = HybridModel(closure; coefficients...)
    ions = map(resident, species)
    seed = map(device, B)
    return init!(
        cuda_hybrid_stepper((n,), (Float64(n),), model, ions; dt = DT, B = seed, options...),
    )
end

close_to(a, b) = isapprox(a, b; atol = 2e-10)
@testset "Steps of the serial model, $(case[1:3])" for case in CASES
    closure, n, shape, coefficients, NB, steps = case
    serial, hosts = serial_case(n, closure, shape, coefficients)
    seeds = closure === CONDUCTING ? (; pe = device(pressure(n))) : (;)
    st = model_of(n, closure, hosts; shape, NB, coefficients, seeds...)
    function compare()
        found, expected = cuda_hybrid_host_snapshot(st), serial.fields
        @test (found.time, found.step) == (serial.time[], serial.step[])
        for (a, b) in zip(found.species, hosts)
            @test all(map(close_to, (a.x..., a.v...), (b.x..., b.v...)))
            @test (a.weight, a.id, a.tag) == (b.weight, b.id, b.tag)
        end
        @test all(map(close_to, found.fields.B, expected.B))
        @test all(map(close_to, found.fields.E, expected.E))
        @test close_to(found.fields.n, expected.n)
        closure === GYROTROPIC || @test close_to(found.fields.pe, expected.pe)
        return found
    end
    compare()
    for h in steps
        @test step!(st; dt = h) === st
        step!(serial, hosts, h; NB)
        found = compare()
        @test (found.last_dt, found.velocity_offset) == (h, -h / 2)
    end
    report, fields = cuda_hybrid_host_diagnostics(st), serial.fields
    pe = closure === CONDUCTING ? fields.pe : nothing
    budget = energy_budget(hosts, fields.B, fields.n, serial.model.closure, serial.g; pe)
    @test collect(values(report.energy)) ≈ collect(values(budget)) atol = 1e-8
    @test (report.time, report.step) == (sum(steps), 3) && report.divergence_max <= 1e-10
    in_directory() do directory
        raw, archive = joinpath(directory, "raw"), joinpath(directory, "archive")
        save_checkpoint(raw, st)
        archive_run(archive, st; rng_seed = 0)
        @test load_archive(archive).meta.backend == "CUDA"
        saved = contents(cuda_hybrid_host_snapshot(st))
        step!(serial, hosts, DT; NB)
        for (load!, path) in ((load_checkpoint!, raw), (load_archive!, archive))
            # The model that takes the file has other numbers of ions.
            others = [row(n, 2n), row(n, n; q = 2, m = 5), row(n, 0; q = 3)]
            st = model_of(n, closure, others; shape, NB, coefficients, seeds...)
            load!(st, path)
            @test isempty(differences(contents(cuda_hybrid_host_snapshot(st)), saved))
            step!(st)
            compare()
        end
        # Do not replace a good file with fields that fail their own reader.
        unchanged = read(raw)
        fill!(st.fields.E[1], 2.0)
        CUDA.synchronize()
        @test_throws "checkpoint Ohm and current replay" save_checkpoint(raw, st)
        @test read(raw) == unchanged
        load_checkpoint!(st, raw)
        @test isempty(differences(contents(cuda_hybrid_host_snapshot(st)), saved))
    end
end

@testset "Hybrid charge follows endpoint positions and weights, $shape" for shape in (CIC(), TSC())
    ions = row(8, 8)
    ions.x[1] .= 0:7
    foreach(a -> fill!(a, 0), ions.v)
    st = model_of(8, THERMAL, [ions]; shape, B = (ones(8), zeros(8), zeros(8)))
    in_directory() do directory
        raw, archive = joinpath(directory, "raw"), joinpath(directory, "archive")
        meta = capture_metadata(; rng_seed = 0)
        for advanced in (false, true)
            advanced && step!(st)
            saved = cuda_hybrid_host_snapshot(st)
            for damage! in (p -> p.weight[1] += 8, p -> p.x[1][1] = 1.0)
                wrong = deepcopy(saved)
                damage!(only(wrong.species))
                serialize(raw, wrong)
                save_run(archive, wrong, meta)
                for (load!, path) in ((load_checkpoint!, raw), (load_archive!, archive))
                    check_rejected(() -> load!(st, path), "checkpoint density replay", st)
                end
            end
            save_checkpoint(raw, st)
            unchanged = read(raw)
            fill!(only(st.species).weight, 2.0)
            CUDA.synchronize()
            @test_throws "checkpoint density replay" save_checkpoint(raw, st)
            @test read(raw) == unchanged
            load_checkpoint!(st, raw)
            @test isequal(saved, cuda_hybrid_host_snapshot(st))
        end
    end
end

@testset "Atomic order with cancellation in the signed velocity sum" begin
    # At each node the number terms are 1, 2^-53 and 2^-53. The velocity
    # terms are 2^53, 1 and -2^53. Their sums depend on atomic order.
    ions = row(4, 12)
    foreach(a -> fill!(a, 0), ions.v)
    for j = 1:4
        rows = (3j-2):3j
        ions.x[1][rows] .= j - 1
        ions.weight[rows] .= (1, 2.0^-53, 2.0^-53)
        ions.v[1][rows] .= (2.0^53, 2.0^53, -2.0^106)
    end
    st = model_of(4, IsothermalElectrons(0.0), [ions]; B = ntuple(_ -> zeros(4), 3))
    saved = cuda_hybrid_host_snapshot(st)
    in_directory() do dir
        raw = joinpath(dir, "raw")
        for (density, flux) in ((1.0, 0.0), (nextfloat(1.0), 1.0))
            fill!(saved.fields.n, density)
            fill!(saved.fields.ninv, inv(density))
            fill!(saved.fields.ui[1], flux / density)
            serialize(raw, saved)
            load_checkpoint!(st, raw)
            @test isequal(saved, cuda_hybrid_host_snapshot(st))
        end
    end
end

@testset "Fixed-interval files, $shape" for (schema, shape) in ((1, CIC()), (2, TSC()))
    # With CIC keep one particle per cell and with TSC one every two cells.
    count = shape == CIC() ? 8 : 4
    fresh() = model_of(8, THERMAL, [row(8, count)]; shape)
    saved = cuda_hybrid_host_snapshot(step!(step!(fresh())))
    # The fixed writer at 93262d55 stored no interval policy.
    legacy = Base.structdiff((; saved..., schema), (; interval_policy = 0))
    check_legacy_hybrid(fresh, cuda_hybrid_host_snapshot, legacy, schema + 2, DT)
end

@testset "A damaged force cannot be carried to the next kick" begin
    for (closure, coefficients) in ((THERMAL, (;)), (SQUARE, (; η = 1 / 16)))
        st = step!(model_of(8, closure, [row(8, 16)]; coefficients))
        saved = cuda_hybrid_host_snapshot(st)
        in_directory() do directory
            path = joinpath(directory, "wrong")
            for (name, component, message) in (
                (:gradp, 1, "gradient or reciprocal does not replay"),
                (:E, 1, "checkpoint Ohm and current replay"),
                (:J, 2, "checkpoint Ohm and current replay"),
            )
                wrong = deepcopy(saved)
                a = getproperty(wrong.fields, name)[component]
                a[end] = iszero(a[end]) ? 1.0 : 0.0
                serialize(path, wrong)
                check_rejected(() -> load_checkpoint!(st, path), message, st)
            end
        end
    end
end

@testset "The individual resistive kicks agree with the stored field, $shape" for shape in
                                                                                  (CIC(), TSC())
    # With one stationary ion of each species at each node and no fields,
    # the shares are exactly one and all slips and the force vanish.
    ions = [row(4, 4), row(4, 4), row(4, 0)]
    for ps in ions[1:2]
        ps.x[1] .= 0:3
        foreach(v -> fill!(v, 0.0), ps.v)
    end
    st = model_of(
        4,
        IsothermalElectrons(0.0),
        ions;
        shape,
        B = ntuple(_ -> zeros(4), 3),
        coefficients = (; η = 1 / 16),
    )
    step!(step!(st))
    saved = cuda_hybrid_host_snapshot(st)
    @test all(a -> all(isone, a), saved.friction.parts)
    @test all(a -> all(iszero, a), saved.friction.field)
    in_directory() do directory
        raw = joinpath(directory, "wrong")
        serialize(raw, (; saved..., time = 2.0^50))
        check_rejected(() -> load_checkpoint!(st, raw), "cannot reach its clock", st)
        for damage! in (
            f -> fill!(f.parts[1], 3.0),
            f -> fill!(f.slips[1][1], 1.0),
            f -> fill!(f.slips[3][2], 1.0),
        )
            wrong = deepcopy(saved)
            damage!(wrong.friction)
            serialize(raw, wrong)
            check_rejected(() -> load_checkpoint!(st, raw), "checkpoint species friction", st)
        end
        save_checkpoint(raw, st)
        fill!(st.fields.friction.slips[1][1], 1.0)
        CUDA.synchronize()
        @test_throws "checkpoint species friction" save_checkpoint(raw, st)
        load_checkpoint!(st, raw)
        @test isequal(saved, cuda_hybrid_host_snapshot(st))
        step!(st)
        @test all(ps -> all(iszero, ps.v[1]), cuda_hybrid_host_snapshot(st).species)
    end
end

@testset "CAM-CL retains a pending magnetic edit" for advanced in (false, true)
    function fresh()
        B = map(device, field(8))
        ions = [resident(row(8, 16))]
        st = cuda_camcl_stepper((8,), (8.0,), HybridModel(THERMAL), ions; dt = DT, B)
        return init_camcl!(st)
    end
    original = fresh()
    advanced && step_camcl!(original)
    # The current still belongs to the last published pair average.
    fill!(original.fields.B[2], 0.0)
    CUDA.synchronize()
    @test cuda_camcl_host_diagnostics(original).magnetic_edit_pending
    in_directory() do directory
        path = joinpath(directory, "cyclic")
        save_checkpoint(path, original)
        archive = joinpath(directory, "archive")
        archive_run(archive, original)
        @test load_archive(archive).meta.backend == "CUDA"
        @test_throws MethodError archive_run(archive, original; backend = "CPU")
        restored = load_checkpoint!(fresh(), path)
        @test isempty(differences(saved_state(restored), saved_state(original)))
        wrong = cuda_camcl_host_snapshot(original)
        a = wrong.core.fields.E[1]
        a[end] = iszero(a[end]) ? 1.0 : 0.0
        serialize(path, wrong)
        check_rejected(() -> load_checkpoint!(restored, path), "checkpoint Ohm", restored)
    end
end

@testset "CAM-CL writers check their saved phase" begin
    function cam(shape)
        ions = row(8, 8)
        ions.x[1] .= 0:7
        foreach(a -> fill!(a, 0.0), ions.v)
        B = map(device, (ones(8), zeros(8), zeros(8)))
        return init_camcl!(
            cuda_camcl_stepper(
                (8,),
                (8.0,),
                HybridModel(THERMAL),
                [resident(ions)];
                dt = DT,
                B,
                shape,
            ),
        )
    end
    for shape in (NGP(), PCS())
        @test_throws "CIC or TSC" cam(shape)
    end
    in_directory() do dir
        raw, arc = joinpath(dir, "cyclic"), joinpath(dir, "archive")
        for shape in (CIC(), TSC()), advanced in (false, true)
            st = cam(shape)
            advanced && step_camcl!(st)
            save_checkpoint(raw, st)
            archive_run(arc, st)
            original = (read(raw), read(arc))
            for target in (:E, :weight, :lag)
                field = if target === :E
                    st.fields.E[1]
                elseif target === :weight
                    only(st.species).weight
                else
                    st.accepted.pair.lag[2]
                end
                fill!(field, 0.25)
                CUDA.synchronize()
                @test_throws ArgumentError save_checkpoint(raw, st)
                @test_throws ArgumentError archive_run(arc, st)
                @test (read(raw), read(arc)) == original
                @test load_checkpoint!(st, raw) === st
            end
            if advanced
                saved = cuda_camcl_host_snapshot(st)
                core = (; saved.core..., step = 2)
                receipt =
                    (; saved.receipt..., opening_time = 2floatmin(Float64), bootstrap = :persistent)
                serialize(raw, (; saved..., core, receipt))
                @test_throws "opening clock" load_checkpoint!(st, raw)
                @test isequal(cuda_camcl_host_snapshot(st), saved)
            end
            @test load_archive!(st, arc) === st
            @test step_camcl!(st, DT / 2) === st
        end
    end
end

@testset "The friction share must stay positive" begin
    # The charge ratio and density are normal, but their product rounds to zero.
    tiny = floatmin(Float64)
    ions = row(4, 4; density = 2.0^-60)
    ions.x[1] .= 0:3
    foreach(v -> fill!(v, 0.0), ions.v)
    species = [ions, row(4, 0; q = tiny, m = tiny)]
    coefficients = (; η = 1 / 16, nfloor = 2.0^-64)
    build() = model_of(4, THERMAL, species; coefficients)
    @test_throws "population 2 friction rejected category 5" build()

    # The main population leaves a normal sum. It must not hide the
    # second species' lost contribution proportional to q^2.
    small = row(4, 4; q = 2.0^-600, m = 2.0^-600)
    small.x[1] .= 0:3
    foreach(v -> fill!(v, 0.0), small.v)
    mixed() = model_of(4, THERMAL, [ions, small]; coefficients)
    @test_throws "population 2 friction moments rejected category 5" mixed()
end

@testset "A refused step changes nothing" begin
    # Every ion moves to the first node, so the others lose their density.
    ions = row(4, 4)
    ions.x[1] .= 0:3
    ions.v[1] .= -ions.x[1] ./ DT
    st = model_of(4, IsothermalElectrons(0.0), [ions]; B = (fill(-0.0, 4), zeros(4), zeros(4)))
    before = saved_state(st)
    leaves = map(ps -> ps.x[1], st.species)
    for (message, operation) in (
        ("density/ion velocity rejected category 5", () -> step!(st)),
        ("must be finite and nonnegative", () -> step!(st; dt = -DT)),
        ("dt/2 must be positive normal", () -> step!(st; dt = floatmin(Float64))),
    )
        @test_throws message operation()
        @test isempty(differences(saved_state(st), before))
        @test all(map(===, map(ps -> ps.x[1], st.species), leaves))
    end
    step!(st; dt = 0)
    @test isempty(differences(saved_state(st), before))
end

@testset "Empty arrays with common storage" begin
    extension = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
    a, b = device(Float64[]), device(Float64[])
    @test extension._ch_independent(Any[a, b]) === nothing
    @test_throws ArgumentError extension._ch_independent(Any[a, reinterpret(UInt64, a)])
end

@testset "D1 CGL principal pressure $shape" for shape in (CIC(), TSC())
    ions = row(4, 4)
    ions.x[1] .= 0:3
    ions.weight .= (1, 2, 1, 1)
    foreach(a -> fill!(a, 0), ions.v)
    closure = CGLElectrons{Float64}(0x1p60, 1.0)
    function make(tilt)
        B = (ones(4), fill(tilt, 4), fill(-tilt, 4))
        return model_of(4, closure, [ions]; B, shape)
    end
    for tilt in (0.0, 0x1p-30, 0x1p-24)
        st = make(tilt)
        s = cuda_hybrid_host_snapshot(st)
        @test s.policy === 2
        r = 2 * BigFloat(tilt)^2
        diagonal(n) = BigFloat(n)^3 / (1 + r)^2 + BigFloat(closure.Cperp) * n * r / sqrt(1 + r)
        n = s.fields.n
        force = Float64(big(π) / 4 * (diagonal(n[2]) - diagonal(n[4])))
        @test s.gyrotropic.fields.divergence[1][1] ≈ force rtol = 16eps() atol = 0
        @test s.fields.E[1][1] ≈ -force / n[1] rtol = 16eps() atol = 0
    end
    st = make(0.0)
    before = cuda_hybrid_host_snapshot(st)
    saved = cuda_hybrid_host_snapshot(step!(st))
    weight = shape isa CIC ? 1.0 : 0.75
    expected = weight * before.fields.E[1][1] * DT / 2
    @test only(saved.species).v[1][1] ≈ expected rtol = 16eps() atol = 0
    in_directory() do dir
        path = joinpath(dir, "axial")
        serialize(path, (; saved..., policy = 1))
        @test_throws ArgumentError load_checkpoint!(st, path)
        @test isequal(cuda_hybrid_host_snapshot(st), saved)
        save_checkpoint(path, st)
        reader = load_checkpoint!(make(0.0), path)
        @test isequal(cuda_hybrid_host_snapshot(reader), saved)
        @test step!(reader; dt = DT / 2) === reader
    end
end

@testset "D1 CGL unequal guide field tilts" for tiny in (2, 3)
    ions = row(4, 4)
    ions.x[1] .= 0:3
    ions.weight .= (1, 2, 1, 1)
    foreach(a -> fill!(a, 0), ions.v)
    closure = CGLElectrons{Float64}(1.0, 0.125)
    B = (ones(4), fill(0.125, 4), fill(0.125, 4))
    fill!(B[tiny], 0x1p-600)
    make() = model_of(4, closure, [ions]; B, shape = CIC())
    st = make()
    s = cuda_hybrid_host_snapshot(st)
    # Squaring the smaller transverse component alone would round to zero.
    r = 0.125^2
    force = π / 4 * (7 * closure.Cpar / (1 + r)^2 + r / sqrt(1 + r))
    @test s.gyrotropic.fields.divergence[1][1] ≈ force rtol = 16eps() atol = 0
    @test all(!iszero, s.gyrotropic.fields.stress[tiny])
    in_directory() do dir
        path = joinpath(dir, "tilt")
        save_checkpoint(path, st)
        @test isequal(cuda_hybrid_host_snapshot(load_checkpoint!(make(), path)), s)
    end
end

@testset "D1 latest stages survive save $law" for law in (CONDUCTING, GYROTROPIC)
    st = model_of(8, law, [row(8, 8)]; B = (ones(8), zeros(8), zeros(8)))
    step!(st)
    in_directory() do dir
        raw, arc = joinpath(dir, "raw"), joinpath(dir, "archive")
        save_checkpoint(raw, st)
        archive_run(arc, st; rng_seed = 0)
        original = (read(raw), read(arc))
        if law === CONDUCTING
            fill!(st.thermal.accepted.adiabatic, 1.0)
        else
            fill!(st.cgl.previous.B[2], 1.0)
        end
        CUDA.synchronize()
        @test_throws "do not replay" save_checkpoint(raw, st)
        @test_throws "do not replay" archive_run(arc, st; rng_seed = 0)
        @test (read(raw), read(arc)) == original
        @test load_checkpoint!(st, raw) === st
        saved = cuda_hybrid_host_snapshot(st)
        # Each of these times rounds away in opening + last_dt.
        for (step, opening_time) in
            ((2, nextfloat(0.0)), (2, 2floatmin(Float64)), (3, 6floatmin(Float64)))
            wrong = if law === CONDUCTING
                (; saved..., step, latest_thermal = (; saved.latest_thermal..., opening_time))
            else
                latest = (; saved.gyrotropic.latest..., opening_time)
                (; saved..., step, gyrotropic = (; saved.gyrotropic..., latest))
            end
            serialize(raw, wrong)
            @test_throws "opening clock" load_checkpoint!(st, raw)
            @test isequal(cuda_hybrid_host_snapshot(st), saved)
        end
        @test step!(st; dt = DT / 2) === st
        @test load_archive!(st, arc) === st
    end
end

@testset "Conducting pressure at the Nyquist frequency" begin
    # With one stationary ion per node the alternating pressure has zero
    # odd derivative. Heat is the only nonzero rate of the coupled system.
    n = 8
    mode = Float64[(-1)^i for i = 1:n]
    function heat(operator, shape)
        ions = row(n, n)
        ions.x[1] .= 0:n-1
        foreach(v -> fill!(v, 0), ions.v)
        return model_of(
            n,
            CONDUCTING,
            [ions];
            B = (ones(n), zeros(n), zeros(n)),
            pe = device(1 .+ mode ./ 8),
            heat_operator = operator,
            shape,
        )
    end
    for (shape, offset) in ((CIC(), 0), (TSC(), 1)),
        (operator, symbol, schema) in ((:faces, 4.0, 11), (:spectral, π^2, 15))

        st = heat(operator, shape)
        step!(st)
        s = cuda_hybrid_host_snapshot(st)
        @test s.schema == schema + offset
        z = -DT * (CONDUCTING.γ - 1) * CONDUCTING.κ_parallel * symbol
        factor = 1 + z + z^2 / 2 + z^3 / 6 + z^4 / 24
        @test s.fields.pe ≈ 1 .+ (factor / 8) .* mode rtol = 5e-14
        @test abs(sum(s.latest_thermal.conduction)) <= 1e-14
        in_directory() do directory
            path = joinpath(directory, "thermal")
            save_checkpoint(path, st)
            other = heat(operator == :faces ? :spectral : :faces, shape)
            check_rejected(() -> load_checkpoint!(other, path), "schema", other)
            recovered = load_checkpoint!(heat(operator, shape), path)
            @test isequal(cuda_hybrid_host_snapshot(recovered), s)
        end
        check_rejected(() -> step!(st; dt = 8.0), "heat", st)
    end
end
