using HybridPlasmaPIC, LinearAlgebra, FFTW, Statistics, Serialization, Test
push!(ARGS, "post")
const source = joinpath(@__DIR__, "quiet.jl")
Base.include_string(@__MODULE__, first(split(read(source, String), "cost(t) =")), source)
function differing(a, b, label)
    diff = [n for n in keys(a) if !same(getproperty(a, n), getproperty(b, n))]
    println((; label, diff))
    if :inner in diff
        differing(a.inner, b.inner, string(label, "_inner"))
    end
    flush(stdout)
end
@testset "Model-scale step 40 and independent snapshots" begin
    mktempdir() do dir
        sim = setup(true)
        load_checkpoint!(sim..., joinpath(workspace, "prior", "bath_24"))
        for _ = 25:39
            step!(sim..., STEP)
        end
        raw, arc = joinpath(dir, "39"), joinpath(dir, "wrapped")
        save_checkpoint(raw, sim...)
        archive_run(arc, sim...; rng_seed = 2)
        borrowed = H._checkpoint_state(sim...)
        held = deepcopy(borrowed)
        frozen = deserialize(raw)
        @test same(frozen, held)
        step!(sim..., STEP)
        expected = deepcopy(H._checkpoint_state(sim...))
        differing(borrowed, frozen, "borrowed_after_stepping")
        @test !same(borrowed, frozen)
        for source in (:held, :frozen, :raw, :arc)
            dest = setup(true)
            if source == :raw
                load_checkpoint!(dest..., raw)
            elseif source == :arc
                load_archive!(dest..., arc)
            else
                H._restore_checkpoint_state!(dest..., deepcopy(source == :held ? held : frozen))
            end
            observed = deepcopy(H._checkpoint_state(dest...))
            @test same(frozen, observed)
            differing(frozen, observed, string(source, "_before"))
            step!(dest..., STEP)
            finish = H._checkpoint_state(dest...)
            differing(expected, finish, string(source, "_after"))
            println((; source, initial = same(frozen, observed), final = same(expected, finish)))
            @test same(expected, finish)
        end
    end
end
