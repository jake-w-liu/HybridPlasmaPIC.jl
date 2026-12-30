using HybridPlasmaPIC, Test, Serialization, LinearAlgebra
const H = HybridPlasmaPIC
@assert VERSION >= v"1.13" && Threads.nthreads() == BLAS.get_num_threads() == 1
const FIXED = length(ARGS) > 0 && first(ARGS) == "fixed"
println((; julia = VERSION, threads = Threads.nthreads(), fixed = FIXED))
change(record; kw...) =
    (record isa H._TAHMaterialStepReport ? H._TAHMaterialStepReport : typeof(record))(
        (get(kw, name, getfield(record, name)) for name in fieldnames(typeof(record)))...,
    )

function damage(saved, material, kind, half, stage)
    r = saved.last_report
    block = material ? r.stages[half] : r.stages
    a = block[stage]
    @assert all(iszero, a.nu) && all(iszero, a.thermal_controller)
    rates = kind == :blocked ? (1, 0) : kind == :dry ? (0, 0) : (1, 1)
    power = kind == :blocked ? (0, 0) : kind == :large ? (100, -100) : (1, -1)
    replacement = change(a; nu = rates, thermal_controller = power)
    updated = Base.setindex(block, replacement, stage)
    stages = material ? Base.setindex(r.stages, updated, half) : updated
    return (; saved..., last_report = change(r; stages))
end

function probe(T, material, kind)
    mesh = ToroidalAnnulusGrid((3, 5, 3); R0 = T(3), r_inner = T(0.5), r_outer = T(1), T)
    p = ParticleSet{3,T}(30)
    load_toroidal_annulus_cold!(p, mesh; number_density = 1)
    beta0 = ntuple(_ -> zeros(T, mesh.n), 3)
    law = material ? :specular : :reject
    reservoir = kind == :blocked ? (nothing, nothing) : kind == :empty ? (0, 0) : (0.25, 0.25)
    st = init!(
        ToroidalAnnulusHybridPIC(
            mesh,
            [p];
            beta0,
            pe0 = 0.25,
            pressure_reservoir = reservoir,
            particle_boundary = law,
        ),
    )
    step!(st, st.owners, T(1 / 32))
    saved = H._checkpoint_state(st)
    bad = damage(saved, material, kind, material ? 2 : 1, 3)
    mktempdir(@__DIR__) do d
        file = joinpath(d, "case")
        archive_run(file, st)
        meta = load_run(file).meta
        for (write_bad, reader) in (
            (() -> serialize(file, bad), load_checkpoint!),
            (() -> save_run(file, bad, meta), load_archive!),
        )
            write_bad()
            if FIXED
                @test_throws "annular pressure contact" reader(st, file)
                @test isequal(H._checkpoint_state(st), saved)
            else
                @test reader(st, file) === st
                @test isequal(H._checkpoint_state(st), bad)
                @test H._restore_checkpoint_state!(st, saved) === st
            end
        end
        st.last_report = bad.last_report
        if FIXED
            prior = read(file)
            for op in (
                () -> toroidal_annulus_diagnostics(st),
                () -> save_checkpoint(file, st),
                () -> archive_run(file, st),
                () -> step!(st, st.owners, T(1 / 128)),
            )
                @test_throws "annular pressure contact" op()
                @test read(file) == prior
            end
            st.last_report = saved.last_report
            @test isequal(H._checkpoint_state(st), saved)
            for (writer, reader) in
                ((save_checkpoint, load_checkpoint!), (archive_run, load_archive!))
                writer(file, st)
                @test reader(st, file) === st
                @test isequal(H._checkpoint_state(st), saved)
            end
        else
            save_checkpoint(file, st)
            @test isequal(deserialize(file), bad)
            archive_run(file, st)
            @test isequal(load_run(file).state, bad)
        end
        @test step!(st, st.owners, T(1 / 128)) === st
        @test st.step == 2
    end
    println((; T, law, kind, accepted = !FIXED))
end
@testset "Face histories" begin
    for T in (Float64, Float32), material in (false, true), kind in (:blocked, :dry, :empty, :large)
        probe(T, material, kind)
    end
end
