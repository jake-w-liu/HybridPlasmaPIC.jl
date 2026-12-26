# The hybrid model on an NVIDIA GPU, against the serial model, which has its own tests in
# test/integrators and test/models. Without the hardware the test fails.
using HybridPlasmaPIC, Test, Main.TestSupport
using Serialization: serialize
import CUDA
include("support/hybrid_migrations.jl")
CUDA.functional() || error("The CUDA hybrid suite requires a working NVIDIA GPU")
CUDA.versioninfo()
CUDA.cuFFT.functional() || error("The CUDA hybrid suite requires cuFFT")
CUDA.allowscalar(false)
const DT = 1 / 128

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
"Ions at equal distances with different velocities in a box of the length n."
function row(n, count; q = 1, m = 1, density = 1)
    ps = ParticleSet{1,Float64}(count; q, m)
    for i = 1:count
        ps.x[1][i] = n * (i - 0.7) / count
        foreach((v, value) -> v[i] = value, ps.v, (cospi(i / 3), 1 / i, -i / 8) ./ 64)
    end
    ps.weight .= density * n / max(count, 1)
    return ps
end
# The highest wave of an even grid has a part in one component.
field(n) = (fill(0.5, n), [(-1)^i / 32 + i / 64 for i = 1:n], [cospi(2i / n) / 16 for i = 1:n])
pressure(n) = [1 / 16 + cospi(2i / n) / 64 for i = 1:n]
function model_of(n, closure, species; coefficients = (;), B = field(n), options...)
    model = HybridModel(closure; coefficients...)
    ions = map(resident, species)
    seed = map(device, B)
    return init!(
        cuda_hybrid_stepper((n,), (Float64(n),), model, ions; dt = DT, B = seed, options...),
    )
end

# Closure, cells, shape, coefficients, parts of a magnetic step and the lengths of the steps.
const THERMAL = IsothermalElectrons(1 / 16)
const SQUARE = PolytropicElectrons(3 / 32, 2.0, 2.0)
const CONDUCTING =
    FieldAlignedConductingElectrons(5 / 3; κ_parallel = 1 / 8, κ_perpendicular = 1 / 64)
const GYROTROPIC = CGLElectrons(1 / 16, 1 / 32, 1.0, 0.5)
const CASES = (
    (THERMAL, 8, CIC(), (;), 2, (DT, DT, DT)),
    (THERMAL, 9, TSC(), (; η = 1 / 16, ηH = 1 / 1024), 1, (DT / 2, 3DT / 4, DT)),
    (SQUARE, 8, TSC(), (; ηH = 1 / 1024), 2, (DT, DT / 2, DT)),
    (SQUARE, 9, CIC(), (; η = 1 / 16), 1, (DT, DT, DT)),
    (CONDUCTING, 8, CIC(), (;), 1, (DT, DT / 2, DT)),
    (GYROTROPIC, 9, TSC(), (;), 1, (DT, DT, DT / 2)),
)
close_to(a, b) = isapprox(a, b; atol = 2e-10)
@testset "Steps of the serial model, $(case[1:3])" for case in CASES
    closure, n, shape, coefficients, NB, steps = case
    hosts = [row(n, 4n), row(n, n + 1; q = 2, m = 5, density = 1 / 4), row(n, 0; q = 3)]
    seeds = closure === CONDUCTING ? (; pe = device(pressure(n))) : (;)
    st = model_of(n, closure, hosts; shape, NB, coefficients, seeds...)
    g = FourierGrid((n,), (Float64(n),))
    serial = HybridStepper(g, HybridModel(closure; coefficients...), shape, 0)
    foreach(copyto!, serial.fields.B, field(n))
    closure === CONDUCTING && copyto!(serial.fields.pe, pressure(n))
    init!(serial, hosts)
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
    budget = energy_budget(hosts, fields.B, fields.n, serial.model.closure, g; pe)
    @test collect(values(report.energy)) ≈ collect(values(budget)) atol = 1e-8
    @test (report.time, report.step) == (sum(steps), 3) && report.divergence_max <= 1e-10
    in_directory() do directory
        raw, archive = joinpath(directory, "raw"), joinpath(directory, "archive")
        save_checkpoint(raw, st)
        archive_run(archive, st; rng_seed = 0)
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
        restored = load_checkpoint!(fresh(), path)
        @test isempty(differences(saved_state(restored), saved_state(original)))
        wrong = cuda_camcl_host_snapshot(original)
        a = wrong.core.fields.E[1]
        a[end] = iszero(a[end]) ? 1.0 : 0.0
        serialize(path, wrong)
        check_rejected(() -> load_checkpoint!(restored, path), "checkpoint Ohm", restored)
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
