# Two separate Julia >= 1.13 processes, same platform, runtime and BLAS.
#   fc8c71e8 with Krylov 0.10.14    write <new folder>
#   current                         read <same folder>
# Optional mode "existing" only requires the two raw files from old_status.jl.
# Modes "write" and "read" accept a subset of case names as extra arguments.
using HybridPlasmaPIC, LinearAlgebra, Serialization, Test
VERSION >= v"1.13" || error("Use Julia 1.13 or newer")
BLAS.set_num_threads(1)
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
const EXACT = "x is a zero-residual solution"
const ORDINARY = "solution good enough given atol and rtol"
const CAPPED = "maximum number of iterations exceeded"
const CURRENT = "residual within tolerance"
const CASES = (
    (:empty, Float64, 19, EXACT),
    (:charged, Float64, 19, ORDINARY),
    (:capped, Float32, 1, CAPPED),
    (:loose, Float64, 1, ORDINARY),
    (:dielectric, Float64, 14, ORDINARY),
    (:repeated, Float64, 15, ORDINARY),
    (:program, Float64, 22, ORDINARY),
)
function fresh(kind, T, final = false)
    mesh = CartesianAMRHierarchy((2, 2), (T(2), T(2)))
    cloud = YeeTriangularCloud(T(0.125))
    p = ParticleSet{2,T}(Int(kind != :empty); q = one(T), m = one(T))
    if kind != :empty
        p.x[1][1], p.x[2][1], p.weight[1] = T(0.5), T(0.5), T(1)
    end
    profile = if kind == :dielectric
        final ? T(3) : T(2)
    elseif kind == :repeated
        final ? T(4) : T(2)
    else
        nothing
    end
    program = if kind == :program
        voltages = [(zero(T), zero(T), zero(T), T(v)) for v in (0.5, 0.75, -0.5)]
        (steps = [0, 1, 3], corners = voltages)
    else
        nothing
    end
    species = [p]
    st = AdaptiveCompositeElectrostaticPIC(
        mesh,
        species;
        clouds = (cloud, cloud),
        permittivity = profile,
        electrode_program = program,
        maxiter = kind == :capped ? 1 : 0,
        atol = kind == :loose ? T(10) : zero(T),
    )
    return init!(st, species), species
end
function at_origin(kind, T)
    st, particles = fresh(kind, T)
    if kind in (:empty, :charged)
        regrid!(st, particles, CartesianAMRHierarchy((2, 2), (T(2), T(2)), ((0, (1, 1)),)))
    elseif kind in (:dielectric, :repeated)
        set_dielectric_permittivity!(st, particles, T(3))
        kind == :repeated && set_dielectric_permittivity!(st, particles, T(4))
    elseif kind == :program
        step!(st, particles, T(1 / 16))
    end
    return st, particles
end
function compare(actual, reference)
    a, pa = actual
    b, pb = reference
    @test isequal(a.phi, b.phi)
    @test isequal(a.mesh.refinements, b.mesh.refinements)
    @test (a.step, a.time, a.regrid_count) == (b.step, b.time, b.regrid_count)
    @test all(
        name -> isequal(getproperty(pa[1], name), getproperty(pb[1], name)),
        (:x, :v, :weight),
    )
    @test a.mesh_work == b.mesh_work && a.physical_defect == b.physical_defect
end
function status_change(record, status)
    solve = record.current.last_solve_report
    data = map(n -> n == :status ? status : getfield(solve, n), fieldnames(typeof(solve)))
    current = merge(record.current, (last_solve_report = typeof(solve)(data...),))
    return merge(record, (; current))
end
function checkcase(dir, kind, T, schema, status, mode, folder)
    prefix = kind == :empty ? "false" : kind == :charged ? "true" : string(kind)
    source = joinpath(folder, prefix * ".jls")
    archive = joinpath(folder, prefix * ".archive")
    reference = at_origin(kind, T)
    if mode == "write"
        save_checkpoint(source, reference...)
        archive_run(archive, reference...; rng_seed = 17)
    end
    original = deserialize(source)
    report = original.current.last_solve_report
    @show kind T original.schema_version report.iterations report.status
    @test original.schema_version == schema
    @test report.status == status
    @test (report.iterations == 0) == (kind in (:loose, :empty))
    @test isequal(original.current.phi, first(reference).phi)
    modes = mode == "existing" ? (:raw,) : (:raw, :archive)
    for file in modes
        loaded = fresh(kind, T, true)
        if file == :raw
            load_checkpoint!(loaded..., source)
        else
            load_archive!(loaded..., archive)
        end
        compare(loaded, reference)
        raw = joinpath(dir, string(kind, "-", file, "-saved.jls"))
        save_checkpoint(raw, loaded...)
        copied = deserialize(raw)
        @test copied.current.last_solve_report.status == status
        @test copied.current.last_solve_report.iterations == report.iterations
        @test copied.current.last_solve_report.max_residual == report.max_residual
        mode == "write" && continue
        altered = joinpath(dir, string(kind, "-", file, "-bad.jls"))
        # Before reloading, reject a malformed message without touching the state.
        for invalid in (CURRENT * " ", status == EXACT ? ORDINARY : EXACT)
            serialize(altered, status_change(original, invalid))
            @test_throws ArgumentError load_checkpoint!(loaded..., altered)
            compare(loaded, reference)
        end
        continuation = fresh(kind, T, true)
        load_checkpoint!(continuation..., raw)
        separate = at_origin(kind, T)
        step!(continuation..., T(1 / 16))
        step!(separate..., T(1 / 16))
        compare(continuation, separate)
        save_checkpoint(raw, continuation...)
        mixed = deserialize(raw)
        @test mixed.current.last_solve_report.status == CURRENT
        if kind in (:empty, :charged)
            @test mixed.regrid_witness.after_solve_report.status == status
        elseif kind == :dielectric
            @test mixed.material_transition.after_solve_report.status == status
        elseif kind == :repeated
            @test mixed.material_series.latest.after_solve_report.status == status
        elseif kind == :program
            @test mixed.neumann_series.latest.after_solve_report.status == status
        end
        saved_again = joinpath(dir, string(kind, "-", file, "-continued.archive"))
        archive_run(saved_again, continuation...; rng_seed = 18)
        load_archive!(loaded..., saved_again)
        step!(loaded..., T(1 / 16))
        step!(separate..., T(1 / 16))
        compare(loaded, separate)
    end
end
mode, folder = ARGS[1:2]
mode in ("write", "read", "existing") || error("Expected write, read or existing")
mode == "write" && mkdir(folder)
@show VERSION pathof(HybridPlasmaPIC) mode folder
@testset "Adaptive Q1 historical CG receipts" begin
    mktempdir(@__DIR__) do dir
        for (kind, T, schema, status) in CASES
            mode == "existing" && !(kind in (:empty, :charged)) && continue
            length(ARGS) > 2 && !(string(kind) in ARGS[3:end]) && continue
            @testset "$kind" begin
                checkcase(dir, kind, T, schema, status, mode, folder)
            end
        end
    end
end
