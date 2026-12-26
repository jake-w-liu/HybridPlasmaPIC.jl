# Checkpoints of the hybrid model: which records it accepts, which arrays can receive them, and
# what the configuration of a model may refer to. Other models check their own fields.
using HybridPlasmaPIC, Test, Main.TestSupport
using Serialization
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const H = HybridPlasmaPIC
const CELLS, LENGTH, STEP = 4, 2.0, 1 / 8

# A closure of a user can refer to any object.
struct CustomElectrons <: H.ElectronClosure
    temperature::Float64
    data::Any
end
H.electron_pressure!(pe, n, closure::CustomElectrons) = pe .= closure.temperature .* n

function population(count; q = 1, m = 2)
    ions = ParticleSet{1,Float64}(count; q, m)
    ions.x[1] .= (0:count-1) .* (LENGTH / count)
    ions.v[2] .= sinpi.(ions.x[1])
    ions.weight .= LENGTH / count
    return ions
end

# The clock of the run does not start at zero.
function plasma(ions = population(8); closure = IsothermalElectrons(0.5), options...)
    model = HybridModel(closure; options...)
    st = HybridStepper(FourierGrid((CELLS,), (LENGTH,)), model, CIC(), 0)
    st.fields.B[3] .= 2:5
    init!(st, ions)
    st.time[] = 2
    return st, ions
end
advance!(st, ions) = step!(st, ions, STEP)

# Changes of a saved record: other values, or a function of the value of one field.
with(; values...) = record -> merge(record, NamedTuple(values))
change(f, name) = record -> merge(record, NamedTuple{(name,)}((f(record[name]),)))
without(names...) = record -> Base.structdiff(record, NamedTuple{names}(names))

@testset "Only a complete record of the same model is restored" begin
    x(f) = change(((x,),) -> (f(x),), :x)
    B(f) = change(B -> (f(B[1]), B[2], B[3]), :B)
    refused = [
        "a valid checkpoint container" => _ -> 7,
        "missing required fields: L, E" => without(:L, :E),
        "checkpoint dimension 2" => with(; D = 2),
        "checkpoint eltype Float32" => with(; T = Float32),
        "checkpoint grid (5,)" => with(; ncell = (5,)),
        "checkpoint box lengths (1.0,)" => with(; L = (1.0,)),
        "checkpoint model type" =>
            with(; model = HybridModel(PolytropicElectrons(0.5, 1.0, 5 / 3))),
        "nfloor must be finite and positive" =>
            with(; model = HybridModel(IsothermalElectrons(0.5), 0.0, 0.0, -1.0, 0.0)),
        "nfloor must be finite" =>
            with(; model = HybridModel(IsothermalElectrons(0.5), 0.0, 0.0, NaN, 0.0)),
        "de2 must be finite and non-negative" =>
            with(; model = HybridModel(IsothermalElectrons(0.5), 0.0, 0.0, 1e-6, -1.0)),
        "checkpoint shape type TSC" => with(; shape = TSC()),
        "tensor temperature law" => with(; conduction_temperature_law = 0),
        "face-conduction history" => with(; conduction_history = 0),
        "metadata requires EvolvingCGLElectrons" => with(; gyrotropic_policy = 0),
        "requires a species collection" =>
            record -> merge(record, (; particle_layout = :collection, species = [record])),
        "checkpoint q type Int64" => with(; q = 1),
        "checkpoint m type Float32" => with(; m = 2.0f0),
        "mass m must be finite and positive" => with(; m = 0.0),
        "checkpoint time type Int64" => with(; time = 1),
        "checkpoint time must be finite" => with(; time = Inf),
        "checkpoint step type Float64" => with(; step = 1.0),
        "checkpoint step must be nonnegative" => with(; step = -1),
        "checkpoint last_dt type Int64" => with(; last_dt = 1),
        "last_dt must be finite and nonnegative" => with(; last_dt = NaN),
        "last_dt must be zero before stepping" => with(; step = 0),
        "inconsistent with its completed clock" => with(; last_dt = 3.0),
        "positions must be stored as a tuple" => change(collect, :x),
        "has 2 position arrays, expected 1" => change(x -> (x..., x...), :x),
        "velocities must be stored as a tuple" => change(collect, :v),
        "has 2 velocity arrays, expected 3" => change(v -> v[1:2], :v),
        "checkpoint weight is Nothing" => with(; weight = nothing),
        "checkpoint x1 is Nothing" => x(_ -> nothing),
        "checkpoint x1 eltype Float32" => x(x -> Float32.(x)),
        "checkpoint x1 length 7" => x(x -> x[1:7]),
        "checkpoint v3 length 0" => change(v -> (v[1], v[2], Float64[]), :v),
        "checkpoint id eltype Int64" => change(id -> Int.(id), :id),
        "checkpoint tag length 0" => with(; tag = UInt32[]),
        "B fields must be stored as a tuple" => change(collect, :B),
        "has 2 E arrays, expected 3" => change(E -> E[1:2], :E),
        "checkpoint B1 is Nothing" => B(_ -> nothing),
        "checkpoint B1 eltype Float32" => B(B -> Float32.(B)),
        "checkpoint B1 axes" => B(B -> B[1:3]),
        "hybrid checkpoint particle data must be finite" => x(a -> fill(Inf, size(a))),
        "hybrid checkpoint particle data must be finite" =>
            change(v -> (v[1], v[2], fill(NaN, size(v[3]))), :v),
        "hybrid checkpoint particle data must be finite" =>
            change(w -> fill(-Inf, size(w)), :weight),
        "hybrid checkpoint field must be finite" => B(a -> fill(NaN, size(a))),
        "hybrid checkpoint field must be finite" =>
            change(e -> (e[1], fill(Inf, size(e[2])), e[3]), :E),
    ]
    check_restart(plasma, advance!; refused)
end

@testset "Algebraic coefficients before the first particle write" begin
    c = IsothermalElectrons(0.5)
    g = FourierGrid((CELLS,), (LENGTH,))
    single = FourierGrid((CELLS,), (Float32(LENGTH),))
    good = HybridModel(c; η = 0.125)
    negative = HybridModel(c, -0.125, 0.0, 1e-6, 0.0)
    invalid = CoulombHybridModel(c, 0.0, Inf, 1e-6, 0.0, 0.1, 0.0)
    for (build, start!, advance!) in
        ((HybridStepper, init!, step!), (CAMCLStepper, init_camcl!, step_camcl!))
        @test_throws "η must be finite and non-negative" build(g, negative, CIC(), 0)
        @test_throws "ηH must be finite" build(g, invalid, CIC(), 0)
        @test_throws "de2 underflows" build(single, HybridModel(c; de2 = 1e-60), CIC(), 0)
        @test build(single, good, CIC(), 0).model === good
        st, ions = build(g, good, CIC(), 0), population(8)
        st.fields.B[3] .= 2:5
        start!(st, ions)
        advance!(st, ions, STEP)
        in_directory() do directory
            path = joinpath(directory, "state")
            save_checkpoint(path, st, ions)
            before = saved_state(st, ions)
            saved = deserialize(path)
            st.model = negative
            @test_throws "η must be finite and non-negative" start!(st, ions)
            @test_throws "η must be finite and non-negative" advance!(st, ions, STEP)
            @test_throws "η must be finite and non-negative" save_checkpoint(path, st, ions)
            st.model = good
            @test isempty(differences(saved_state(st, ions), before))
            @test isequal(deserialize(path), saved)
            serialize(path, (; saved..., model = negative))
            check_rejected(() -> load_checkpoint!(st, ions, path), "η must be finite", st, ions)
        end
    end
end

@testset "A failed save preserves the preceding hybrid checkpoint" begin
    in_directory() do dir
        path = joinpath(dir, "plasma")
        st, ps = plasma()
        advance!(st, ps)
        save_checkpoint(path, st, ps)
        before = read(path)
        st.fields.E[2][1] = Inf
        @test_throws "hybrid checkpoint field must be finite" save_checkpoint(path, st, ps)
        @test read(path) == before
        load_checkpoint!(st, ps, path)
        @test all(isfinite, st.fields.E[2])
    end
end

@testset "A record of several populations restores only as many" begin
    both() = plasma([population(8), population(4; q = 2, m = 5)])
    refused = [
        "unsupported checkpoint particle layout" => with(; particle_layout = :other),
        "species must be an ordered vector" => change(Tuple, :species),
        "missing required fields: weight" =>
            change(s -> [s[1], without(:weight)(s[2])], :species),
        "population count does not match" => change(species -> species[1:1], :species),
        "requires a collection checkpoint" =>
            record -> merge(without(:particle_layout)(record), record.species[1]),
    ]
    check_restart(both, advance!; refused)
    st, species = both()
    single = ParticleSet{1,Float32}[]
    in_directory() do directory
        path = joinpath(directory, "checkpoint")
        save_checkpoint(path, st, species)
        for (message, destination) in (
            "independent particle storage" => [species[1], species[1]],
            "match the stepper dimension and precision" => single,
        )
            check_rejected(() -> load_checkpoint!(st, destination, path), message, st, species)
        end
        @test_throws "match the stepper dimension" save_checkpoint(path, st, single)
    end
end

@testset "A restart replaces the configuration and fills the arrays of the caller" begin
    # Five particles share one array, whose last row belongs to nobody.
    function windows(count, storage = fill(-7.0, count + 1, 5))
        x, vx, vy, vz, weight = (view(storage, 1:count, j) for j = 1:5)
        id, tag = zeros(UInt64, count), zeros(UInt32, count)
        return storage, ParticleSet{1,Float64}((x,), (vx, vy, vz), weight, id, tag, 1, 1)
    end
    st, ions = plasma(; η = 0.02, ηH = 0.001, nfloor = 1e-5, de2 = 0.1)
    advance!(st, ions)
    saved = saved_state(st, ions)
    in_directory() do directory
        path = joinpath(directory, "checkpoint")
        save_checkpoint(path, st, ions)
        advance!(st, ions)
        next = saved_state(st, ions)
        storage, fixed = windows(8)
        hot = IsothermalElectrons(2.0)
        for destination in (population(3), population(9), fixed)
            other, _ = plasma(; closure = hot)
            @test load_checkpoint!(other, destination, path) === other
            @test isempty(differences(saved_state(other, destination), saved))
            advance!(other, destination)
            @test isempty(differences(saved_state(other, destination), next))
        end
        @test storage[1:8, 1] == ions.x[1]
        @test all(==(-7), storage[9, :])

        twice = population(8)
        twice.v = (twice.x[1], twice.v[2], twice.v[3])
        for (message, destination) in
            ("must not alias" => twice, "cannot resize from 9" => last(windows(9)))
            check_rejected(() -> load_checkpoint!(st, destination, path), message, st, ions)
        end
    end
end

# A restart replaces the configuration by the saved copy but keeps the arrays of the run. A
# closure that refers to such an array would then see values that no longer change.
@testset "The configuration must not refer to what the run changes" begin
    st, ions = plasma(; closure = CustomElectrons(0.5, nothing))
    refer_to!(data) = st.model = HybridModel(CustomElectrons(0.5, data))
    table = [1.0, 2.0, 3.0, 4.0]
    in_directory() do directory
        path = joinpath(directory, "checkpoint")
        for (message, data) in (
            "evolving simulation storage" => st.fields.B[3],
            "evolving simulation storage" => view(st.fields.E[1], 2:3),
            "evolving simulation storage" => reshape(ions.x[1], 2, 4),
            "evolving simulation storage" => reinterpret(Int64, ions.weight),
            "evolving simulation storage" => Dict(:profile => (1, Ref(ions.v[1]))),
            "evolving simulation storage" => () -> st,
            "evolving simulation storage" => st.time,
            "evolving simulation storage" => st.g.cbuf,
            "process-local native resource" => FourierGrid((4,), (1.0,)).plan,
            "process-local native resource" => Ptr{Cvoid}(1),
            "serialization copies" => (view(table, 1:3), view(table, 2:4)),
        )
            refer_to!(data)
            @test_throws message save_checkpoint(path, st, ions)
            @test !ispath(path)
        end
        # Everything else returns with its values and with the links among its parts.
        cycle = Any[]
        push!(cycle, cycle)
        bits = BitVector([true, false])
        refer_to!((table, table, cycle, bits, big(12), r"x", Dict(:k => st.g.kfull), C_NULL))
        save_checkpoint(path, st, ions)
        other, _ = plasma(; closure = CustomElectrons(2.0, nothing))
        load_checkpoint!(other, population(8), path)
        first, second, ring, values... = other.model.closure.data
        @test first === second !== table
        @test first == table
        @test only(ring) === ring
        @test values == (bits, big(12), r"x", Dict(:k => st.g.kfull), C_NULL)
    end
end

@testset "Scalar PIC checkpoints reject overlapping destinations and nonfinite data" begin
    grid() = FourierGrid((4,), (8.0,))
    particles(n) = ParticleSet{1,Float64}(n; q = -1.0)
    electric(es) = es isa Electrostatic1D ? es.E : es isa EMPIC1D ? es.Ex : es.E[1]
    for F in (Electrostatic1D, ElectrostaticPIC, EMPIC1D, EMPIC), count in (2, 4)
        ps, source = particles(count), F(grid(), count)
        ps.x[1] .= (0:count-1) .* (8 / count) .+ 1 / 8
        es = F in (Electrostatic1D, ElectrostaticPIC)
        (es ? init_espic! : init_empic!)(source, ps)
        in_directory() do dir
            raw, archive = joinpath(dir, "raw"), joinpath(dir, "archive")
            save_checkpoint(raw, source, ps)
            archive_run(archive, source, ps; rng_seed = 1)
            for (restore, path) in ((load_checkpoint!, raw), (load_archive!, archive))
                dest, candidate = F(grid(), 4), particles(4)
                field = electric(dest)
                fill!(field, 7.0)
                for a in (field, dest.g.kvec[1], first(H._scalar_pic_buffers(dest)))
                    candidate.x = (a,)
                    before = copy(a)
                    @test_throws "must not alias" restore(dest, candidate, path)
                    @test a == before
                    @test candidate.weight == ones(4)
                    @test field == fill(7.0, 4)
                end
                candidate.x = (zeros(4),)
                restore(dest, candidate, path)
                @test candidate.x == ps.x
                @test electric(dest) == electric(source)
            end
            broken = deserialize(raw)
            (es ? broken : broken.electrons).v[2][1] = NaN
            serialize(raw, broken)
            @test_throws "must be finite" load_checkpoint!(source, ps, raw)
            @test all(isfinite, ps.v[2])
            electric(source)[1] = Inf
            @test_throws "must be finite" archive_run(archive, source, ps; rng_seed = 1)
            load_archive!(source, ps, archive)
            @test all(isfinite, electric(source))
        end
    end
end
