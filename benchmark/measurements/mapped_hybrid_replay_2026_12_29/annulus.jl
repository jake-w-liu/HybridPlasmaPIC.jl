using Test, Serialization, HybridPlasmaPIC
const H = HybridPlasmaPIC
@assert realpath(pkgdir(H)) == realpath(pwd())
@assert VERSION >= v"1.13"
println((; julia = VERSION, threads = Threads.nthreads()))
change(rec; kw...) =
    typeof(rec)((get(kw, name, getfield(rec, name)) for name in fieldnames(typeof(rec)))...)

function annular(T)
    mesh = ToroidalAnnulusGrid((3, 5, 3); R0 = T(3), r_inner = T(0.5), r_outer = T(1), T)
    p = ParticleSet{3,T}(30)
    load_toroidal_annulus_cold!(p, mesh; number_density = 1)
    st = init!(ToroidalAnnulusHybridPIC(mesh, [p]; pe0 = 0.25))
    for advance in (false, true)
        advance && step!(st, st.owners, T(2.0^-12))
        s = H._checkpoint_state(st)
        z = s.last_endpoint
        forged = z.divergence_tolerance
        @test z.divergence < forged
        z1 = change(z; divergence = forged)
        r1 = isnothing(s.last_report) ? nothing : change(s.last_report; endpoint = z1)
        bad = merge(s, (last_endpoint = z1, last_report = r1))
        mktempdir() do d
            file = joinpath(d, "forged")
            serialize(file, bad)
            @test_throws "endpoint divergence differs" load_checkpoint!(st, file)
            @test isequal(H._checkpoint_state(st), s)
            archive_run(file, st)
            good = load_run(file)
            save_run(file, bad, good.meta)
            @test_throws "endpoint divergence differs" load_archive!(st, file)
            @test isequal(H._checkpoint_state(st), s)
            st.last_endpoint = z1
            st.last_report = r1
            before = read(file)
            for op in (
                () -> step!(st, st.owners, T(2.0^-13)),
                () -> save_checkpoint(file, st),
                () -> archive_run(file, st),
                () -> toroidal_annulus_diagnostics(st),
            )
                @test_throws "endpoint divergence differs" op()
                @test read(file) == before
            end
            st.last_endpoint = z
            st.last_report = s.last_report
            @test isequal(H._checkpoint_state(st), s)
            save_checkpoint(file, st)
            load_checkpoint!(st, file)
            @test isequal(H._checkpoint_state(st), s)
        end
        println(
            "annulus corruption refused ",
            T,
            " step=",
            s.step,
            " original=",
            Float64(z.divergence),
            " forged=",
            Float64(forged),
        )
    end
end

@testset "Annulus divergence and recovery in $T" for T in (Float32, Float64)
    annular(T)
end
