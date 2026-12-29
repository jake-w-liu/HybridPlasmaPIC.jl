using Test, Serialization, HybridPlasmaPIC
const H = HybridPlasmaPIC
@assert realpath(pkgdir(H)) == realpath(pwd()) && VERSION >= v"1.13"
println((; julia = VERSION, threads = Threads.nthreads()))
const mode, root = ARGS
@assert mode in ("old", "center", "all")
const old = mode == "old"
old && mkpath(root)
function shear(T, n; opts...)
    g = FourierGrid(n, T.((3, 3, 3)))
    mesh = PeriodicShearGrid(g; amplitude = 0.25)
    p = ParticleSet{3,T}(prod(n))
    load_sheared_uniform!(p, mesh; number_density = 1)
    ShearedPeriodicHybridPIC(mesh, [p]; Te = 0, opts...)
end
function io!(new, st, T)
    path = joinpath(root, "oldshear$(T)")
    if old
        save_checkpoint(path, st)
        archive_run(path * ".arc", st; rng_seed = 251)
        @test deserialize(path).schema === 2
        step!(st, st.owners, T(1 / 1024))
        save_checkpoint(path * ".next", st)
        println("schema 2 actual writer ", T, " ", deserialize(path).last_report)
        return
    end
    for (file, loader) in ((path, load_checkpoint!), (path * ".arc", load_archive!))
        cur = new()
        loader(cur, file)
        record = H._checkpoint_state(cur, cur.owners)
        before = deserialize(path)
        @test record.schema === 3
        @test iszero(cur.last_report.divergence)
        @test isequal(
            record,
            merge(
                before,
                (schema = 3, configuration = record.configuration, last_report = cur.last_report),
            ),
        )
        step!(cur, cur.owners, T(1 / 1024))
        next = H._checkpoint_state(cur, cur.owners)
        expected = deserialize(path * ".next")
        @test isequal(
            next,
            merge(
                expected,
                (schema = 3, configuration = record.configuration, last_report = cur.last_report),
            ),
        )
        mktempdir() do dir
            raw, arc = joinpath(dir, "new"), joinpath(dir, "newarc")
            save_checkpoint(raw, cur)
            archive_run(arc, cur; rng_seed = 251)
            @test isequal(deserialize(raw), load_run(arc).state)
            for (p, f) in ((raw, load_checkpoint!), (arc, load_archive!))
                dst = new()
                f(dst, p)
                @test isequal(next, H._checkpoint_state(dst, dst.owners))
            end
            corrupted = merge(
                before,
                (last_report = ShearedHybridFieldReport{T}(T(eps(T)), T(1024eps(T)), T(0), true),),
            )
            serialize(raw, corrupted)
            @test_throws "divergence receipt" load_checkpoint!(cur, raw)
            @test isequal(next, H._checkpoint_state(cur, cur.owners))
        end
    end
    println("both schemas continued with retained particle and field values ", T)
end
function check_uniform(T)
    for nz in (3, 5, 7, 9, 11, 13, 15, 17, 21, 23, 27, 31)
        st = init!(shear(T, (3, 3, nz)))
        @test iszero(st.last_report.divergence)
        @test iszero(st.last_report.source_norm)
        @test all(isone, st.beta[3])
        @test all(a -> all(iszero, a), st.fields.J)
        step!(st, st.owners, T(1 / 1024))
        @test iszero(st.last_report.divergence)
        st.beta[3][1, 1, end] = nextfloat(one(T))
        @test_throws "divergence gate" init!(st)
    end
    println("12 axial sizes at default tolerance ", T)
    for n in ((7, 3, 3), (3, 7, 3), (7, 7, 7), (11, 7, 5), (3, 5, 13))
        for b in ((0, 0, 1), (0, 1, 0), (1, 0, 0))
            st = init!(shear(T, n; B0 = b))
            @test iszero(st.last_report.divergence)
            peak = maximum(a -> maximum(abs, a), st.fields.J)
            result = try
                step!(st, st.owners, T(1 / 1024))
                :success
            catch exc
                sprint(showerror, exc)
            end
            @test iszero(peak) && result === :success
            println(
                "zero-noise study T=",
                T,
                " n=",
                n,
                " b=",
                b,
                " max initial |J|=",
                peak,
                " first step=",
                result,
            )
        end
    end
end
function check_alias(T)
    for role in (:metric, :kvec, :kfull)
        initial = shear(T, (3, 3, 3))
        mesh = initial.mesh
        tracers = ParticleSet{3,T}(3)
        fill!(tracers.weight, 0)
        data = role == :metric ? mesh._s : getproperty(mesh.logical, role)[1]
        tracers.x = (data, tracers.x[2], tracers.x[3])
        start = copy(data)
        @test_throws "independent storage" ShearedPeriodicHybridPIC(
            mesh,
            [initial.owners[1], tracers];
            Te = 0,
        )
        @test isequal(start, data)
    end
    st = init!(shear(T, (3, 3, 3); B0 = (1, 1, 1)))
    s = H._checkpoint_state(st, st.owners)
    mktempdir() do dir
        raw = joinpath(dir, "valid")
        save_checkpoint(raw, st)
        before = read(raw)
        for data in (st.mesh._s, st.g.kvec[1], st.g.kfull[2], st.g.ik[3])
            valid = copy(data)
            fill!(data, 0)
            for op in (
                () -> step!(st, st.owners, T(1 / 1024)),
                () -> save_checkpoint(raw, st),
                () -> archive_run(raw, st; rng_seed = 251),
                () -> load_checkpoint!(st, raw),
                () -> sheared_hybrid_diagnostics(st),
            )
                @test_throws "changed" op()
                @test read(raw) == before
            end
            copyto!(data, valid)
            @test isequal(H._checkpoint_state(st, st.owners), s)
        end
    end
end
@testset "A251 $mode integration" begin
    for T in (Float32, Float64)
        @testset "migration $T" begin
            new() = shear(T, (3, 3, 7); div_atol = 1024eps(T))
            io!(new, init!(new()), T)
        end
        old && continue
        @testset "default tolerance $T" begin
            check_uniform(T)
        end
        if mode == "all"
            @testset "storage $T" begin
                check_alias(T)
            end
        end
        flush(stdout)
    end
end
