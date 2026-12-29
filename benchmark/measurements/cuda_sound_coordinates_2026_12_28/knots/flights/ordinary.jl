include("header.jl")
include("plasma.jl")
function run(phase, n, shape, cam)
    g = plasma(n)
    name = joinpath(ARGS[2], "ordinary-$(length(n))-$(nameof(typeof(shape)))-$cam")
    st = init!(make_hybrid(g, shape, cam))
    a = CUDA.context()
    b = CUDA.stream()
    for j = 0:2
        record = snap(st, cam)
        file = name * "-$j"
        raw = file * ".dat"
        arc = file * ".arc"
        if phase == "write"
            save_checkpoint(raw, st)
            archive_run(arc, st; rng_seed = 9)
            println("WRITE ", (n, shape, cam, j, core(record, cam).schema))
        else
            old = deserialize(raw)
            println(
                "FRESH ",
                (
                    n,
                    shape,
                    cam,
                    j,
                    rms_difference(record, old, cam),
                    isequal(ignore_runtime(record, cam), ignore_runtime(old, cam)),
                ),
            )
            for (load, path) in ((load_checkpoint!, raw), (load_archive!, arc))
                dest = make_hybrid(g, shape, cam, true)
                try
                    load(dest, path)
                    saved = snap(dest, cam)
                    exact = isequal(ignore_runtime(old, cam), ignore_runtime(saved, cam))
                    @test exact
                    if j < 2
                        next = snap(step!(dest; dt = (j == 0 ? g.h : g.h / 2)), cam)
                        oldnext = deserialize(name * "-$(j+1).dat")
                        defect = rms_difference(next, oldnext, cam)
                        @test defect < 2e-5
                        @test isequal(ignore_runtime(next, cam), ignore_runtime(oldnext, cam))
                        println(
                            "RESTORE ",
                            (
                                n,
                                shape,
                                cam,
                                j,
                                load,
                                exact,
                                defect,
                                isequal(ignore_runtime(next, cam), ignore_runtime(oldnext, cam)),
                            ),
                        )
                    else
                        println("RESTORE ", (n, shape, cam, j, load, exact))
                    end
                catch err
                    println("FAILED ", (n, shape, cam, j, load, sprint(showerror, err)))
                    rethrow()
                end
            end
        end
        @test a == CUDA.context() && b == CUDA.stream()
        flush(stdout)
        j == 2 || step!(st; dt = (j == 0 ? g.h : g.h / 2))
    end
end
@testset "Ordinary hybrid and CAM-CL histories" begin
    for (n, shapes) in (((17, 15), (CIC(), TSC())), ((7, 7, 7), (NGP(), PCS())))
        for shape in shapes, cam in (false, true)
            run(ARGS[1], n, shape, cam)
        end
    end
end
