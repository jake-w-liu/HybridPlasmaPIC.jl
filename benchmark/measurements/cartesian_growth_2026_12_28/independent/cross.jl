function cross_io(kind, writer)
    n, T, shape = (4, 5), Float32, CIC()
    label = String(kind)
    law =
        kind == :photo ? (; photoionization = (; photolaw..., capacity = 35, hazard = 6)) :
        (; pair_supply = (; pairlaw..., capacity = 35, rate = 95))
    root = joinpath(mkpath(only(ARGS)), label * "-cross")
    independent() = setup(n, T, shape; law...)
    ignore_runtime(s) = merge(s, (; runtime = nothing))
    if writer
        st = init!(setup(n, T, shape; rows = seed_rows(n, T; counts = (3, 1)), law...))
        step!(st)
        step!(st)
        save_checkpoint(root * ".raw", st)
        archive_run(root * ".arc", st; rng_seed = 32)
        serialize(root * ".initial", ignore_runtime(snapshot(st)))
        serialize(root * ".final", ignore_runtime(snapshot(step!(st))))
        return
    end
    for (load!, file) in ((load_checkpoint!, ".raw"), (load_archive!, ".arc"))
        st = independent()
        load!(st, root * file)
        @test isequal(ignore_runtime(snapshot(st)), deserialize(root * ".initial"))
        @test isequal(ignore_runtime(snapshot(step!(st))), deserialize(root * ".final"))
    end
end
@testset "Fresh process cross-runtime continuation" begin
    for kind in (:photo, :pair)
        cross_io(kind, pkgversion(CUDA) == v"6.6.0")
    end
end
flush(stdout)
