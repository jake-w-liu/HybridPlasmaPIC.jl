using HybridPlasmaPIC, Test, LinearAlgebra
@assert VERSION >= v"1.13" && Threads.nthreads() == BLAS.get_num_threads() == 1
@assert realpath(pathof(HybridPlasmaPIC)) == realpath("src/HybridPlasmaPIC.jl")
const patched = only(ARGS) == "after"
@show VERSION Threads.nthreads() BLAS.get_num_threads() pathof(HybridPlasmaPIC) patched
function evaluate(yee, operation, swap)
    p = ParticleSet{1,Float64}(1; q = 0, m = 1)
    p.v[1][1], p.weight[1] = 1 / 2, 1
    st = if yee
        g = YeeGrid((5,), (5.0,); boundaries = (:periodic,))
        ImplicitYeeEMPICStepper(g, [p]; shape = YeeTriangularCloud(0.5))
    else
        ImplicitEMPICStepper(FourierGrid((5,), (5.0,)), CIC(), [p])
    end
    @assert hasfield(typeof(st), :_bound_owners) == patched
    report = yee ? implicit_yee_em_diagnostics : implicit_em_diagnostics
    init!(st, st.owners)
    mktempdir() do dir
        file, archive = joinpath(dir, "state"), joinpath(dir, "archive")
        if operation === :checkpoint
            save_checkpoint(file, st, st.owners)
        elseif operation === :archive
            archive_run(archive, st, st.owners; rng_seed = 17)
        end
        clone = ParticleSet{1,Float64}(p.x, p.v, p.weight, p.id, p.tag, p.q, p.m)
        @test clone !== p && only(clone.x) === only(p.x)
        swap && (st.owners[1] = clone)
        outcome = try
            if operation === :checkpoint
                load_checkpoint!(st, st.owners, file)
            elseif operation === :archive
                load_archive!(st, st.owners, archive)
            elseif operation === :diagnostics
                report(st)
            elseif operation === :step
                step!(st, st.owners, 1 / 4)
            else
                error("unknown operation")
            end
            :accepted
        catch err
            err isa ArgumentError && occursin("population identity", sprint(showerror, err)) ||
                rethrow()
            :rejected
        end
        xp, xc = only(only(p.x)), only(only(clone.x))
        println((; yee, operation, swap, outcome, xp, xc))
        @test outcome == (swap && patched ? :rejected : :accepted)
        moved = operation === :step && outcome === :accepted
        @test st.step[] == Int(moved) && st.time[] == (moved ? 1 / 4 : 0)
        @test xp == (moved && !swap ? 1 / 8 : 0)
        @test xc == (moved && swap ? 1 / 8 : 0)
    end
end
@testset "Matched legitimate and substituted populations" begin
    for yee in (false, true),
        op in (:step, :diagnostics, :checkpoint, :archive),
        swap in (false, true)

        evaluate(yee, op, swap)
    end
end
