using Main.TestSupport: contents, differences
function continuity_restart(T)
    build(; layout = (NR, 1)) =
        streaming(T, NR == 1, 3, 2, 12; n = (5, 5, 3), layout, max_jv_shrink = 0)
    s, ps = build()
    step!(s, ps, T(6))
    function image(st)
        f = st.fields
        fields = map(parent, (f.E..., f.B..., f.J..., f.Jraw..., f.rho_n, f.rho_np1))
        contents(
            fields,
            st.owners,
            st.source_bindings,
            st.time[],
            st.step[],
            st.last_dt[],
            st.last_report,
        )
    end
    before = image(s)
    dir = MPI.bcast(RANK == 0 ? mktempdir() : "", 0, COMM)
    path = joinpath(dir, "state")
    if NR == 1
        save_checkpoint(path, s, ps)
        archive_run(joinpath(dir, "archive"), s, ps; rng_seed = 143)
    else
        save_mpi_checkpoint(path, s)
    end
    restored, qs = build()
    if NR == 1
        load_checkpoint!(restored, qs, path)
        @test isempty(differences(image(restored), before))
        load_archive!(restored, qs, joinpath(dir, "archive"))
    else
        load_mpi_checkpoint!(restored, path)
    end
    @test isempty(differences(image(restored), before))
    @test step!(restored, qs, zero(T)) === restored
    @test isempty(differences(image(restored), before))
    old = restored.last_report
    if iszero(RANK)
        R = typeof(old)
        vals = ntuple(
            i -> fieldname(R, i) === :linear_iterations ? 0 : getfield(old, i),
            fieldcount(R),
        )
        restored.last_report = R(vals...)
    end
    bad = image(restored)
    @test_throws Exception step!(restored, qs, T(1 / 32))
    @test !restored.busy && isempty(differences(image(restored), bad))
    restored.last_report = old
    @test step!(s, ps, T(1 / 32)) === s
    @test step!(restored, qs, T(1 / 32)) === restored
    @test isempty(differences(image(restored), image(s)))
    if NR > 1
        next, src = build(; layout = (1, NR))
        load_mpi_checkpoint!(next, path; repartition = true)
        @test !next.busy && next.time[] == T(6)
        diag = implicit_em_diagnostics(next)
        @test isempty(differences(contents(diag.last_report), contents(old)))
        @test step!(next, src, T(1 / 32)) === next
        @test next.step[] == restored.step[] == 2
    end
    MPI.Barrier(COMM)
end
@testset "High-weight interval, complete restart and invalid-work rollback" begin
    foreach(continuity_restart, (Float32, Float64))
end
