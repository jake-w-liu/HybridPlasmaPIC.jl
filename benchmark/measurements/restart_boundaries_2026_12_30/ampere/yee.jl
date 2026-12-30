# Julia >=1.13, arguments before|after. Diagnostics, raw checkpoint, archive
# and live calls are separate observations on independently initialized models.
module PeriodicShear
using HybridPlasmaPIC, Test, Serialization
@assert VERSION >= v"1.13" && only(ARGS) in ("before", "after")
const PATCHED = only(ARGS) == "after"
const H = HybridPlasmaPIC
const TEXT = "current violates the recorded Ampère residual"

function pair(T, D, law, count)
    n = ntuple(_ -> 2, D)
    grid = YeeGrid(n, T.(n); boundaries = ntuple(_ -> :periodic, D))
    rows = [ParticleSet{D,T}(1; q, m = 1) for q in (-1, 1)]
    for p in rows
        p.weight[1] = one(T)
        p.v[3][1] = T(0.5)
    end
    st = ImplicitYeeEMPICStepper(
        grid,
        rows;
        shape = YeeTriangularCloud(T(1 / 4)),
        kinematics = law,
        subcycles = count,
    )
    init!(st, rows)
    st, rows
end

function shear!(a)
    for I in CartesianIndices(a)
        a[I] = isodd(I[1]) ? 1 : -1
    end
    @test iszero(sum(a))
end

function experiment(dir, T, D, law, count)
    h = T(1 / 4)
    build() = pair(T, D, law, count)
    model, rows = build()
    step!(model, rows, h)
    r = H._pyee_common_report(model.last_report)
    @test iszero(r.newton_iterations) && all(iszero, r.exact_residuals)
    @test all(iszero, (model.fields.E..., model.fields.B..., model.J...))
    @test iszero(r.energy_change) && all(iszero, r.defects)
    @test all(p -> p.v[3][1] == T(0.5), rows)
    file = joinpath(dir, "shear-$T-$D-$law-$count")
    archive = file * "-run"
    save_checkpoint(file, model, rows)
    archive_run(archive, model, rows; rng_seed = 7)
    clean = read(file)
    pristine = deserialize(file)
    # No explicit opening fields are retained for a single-orbit raw
    # record. Subcycled files are independently checked by full replay.
    if count == 1
        shear!(pristine.current[3])
        serialize(file, pristine)
        other, species = build()
        if PATCHED
            @test_throws TEXT load_checkpoint!(other, species, file)
            @test other.step[] == 0
        else
            @test load_checkpoint!(other, species, file) === other
            @test other.step[] == 1
        end
        write(file, clean)
    end
    shear!(model.J[3])
    for operation in (() -> implicit_yee_em_diagnostics(model), () -> step!(model, rows, zero(T)))
        if PATCHED
            @test_throws TEXT operation()
        else
            @test operation() !== nothing
        end
    end
    if PATCHED
        @test_throws TEXT save_checkpoint(file, model, rows)
        @test_throws TEXT archive_run(file * "-damaged", model, rows; rng_seed = 9)
        @test_throws TEXT step!(model, rows, h)
        @test model.step[] == 1 && iszero(sum(model.J[3])) && maximum(abs, model.J[3]) == 1
        @test read(file) == clean
    end
    fill!(model.J[3], zero(T))
    @test step!(model, rows, h) === model
    for (loader, path) in ((load_checkpoint!, file), (load_archive!, archive))
        other, species = build()
        loader(other, species, path)
        step!(other, species, h)
        @test other.step[] == 2 && other.time[] == model.time[]
        @test H._pyee_same_orbit_report(other.last_report, model.last_report)
        @test all(i -> isequal(rows[i].x, species[i].x), eachindex(rows))
    end
    println((; T, D, law, count, PATCHED, residual = r.exact_residuals, actual = h))
end

@testset "Alternating transverse current on identical moving charge pairs" begin
    println((; VERSION, source = pathof(HybridPlasmaPIC)))
    mktempdir() do dir
        for T in (Float64, Float32),
            D in (2, 3),
            law in (:nonrelativistic, :relativistic),
            count in (1, 2)

            experiment(dir, T, D, law, count)
        end
    end
end
end
