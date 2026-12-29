module DryCalendar
using LinearAlgebra
BLAS.set_num_threads(1)
const original = only(ARGS) == "original"
const impossible = Ref(0)
include(joinpath(@__DIR__, "..", "check.jl"))
function exact_dry()
    cap = Q(2)^-20
    cfg = (capacity = cap, cooling_power = cap)
    fresh() =
        beam((; species_dt = [3 / 8, 0], event_budget = 16); variable_dt = false, receiver = cfg)
    run = fresh()
    for i = 1:4
        step!(run...)
    end
    state = H._checkpoint_state(run...)
    @test state.inner.event_phase.report.initial.last[1] == 3 // 8
    @test state.ledger.total.energy - state.ledger.last.energy > 2cap
    @test state.receiver_history.before.absorbed.energy == 5cap / 4
    @test state.receiver_history.before.released == cap / 2
    # Enumerate every reachable earlier state for any cumulative demand
    # over two capacities. One of the first two intervals saturated.
    # Compute all terminal (heat, release) pairs on the 1/16 lattice.
    reachable = Set{Tuple{Int,Int}}()
    for a = 0:40, b = 0:40
        a + b > 32 || continue
        h = c = 0
        for d in (a, b, 0)
            c += min(4, h - c)
            h += min(16 - h + c, d)
        end
        push!(reachable, (h, c))
    end
    @show sort(collect(reachable))
    for heat = 17:19, release = (heat-12):8
        before = state.receiver_history.before
        before = (
            absorbed = merge(before.absorbed, (energy = heat * cap / 16,)),
            released = release * cap / 16,
        )
        entered = (heat, release) in reachable
        @test entered == (release == 8 || heat - release == 12)
        after = H._empic_receiver_advance(
            state.receiver,
            before,
            state.ledger.last,
            Q(state.inner.last_dt),
        )
        edit = merge(state, (; receiver_history = (; before, after)))
        dest = fresh()
        step!(dest...)
        valid = H._checkpoint_state(dest...)
        mktempdir() do dir
            archive = joinpath(dir, "x.arc")
            raw = joinpath(dir, "x.raw")
            archive_run(archive, run...; rng_seed = 243)
            meta = H.load_run(archive).meta
            H.save_run(archive, edit, meta)
            serialize(raw, edit)
            for (readf, file) in ((load_checkpoint!, raw), (load_archive!, archive))
                !entered && (impossible[] += 1)
                if entered || original
                    # Only an energy test. Earlier momentum is not reconstructed.
                    @test readf(dest..., file) === first(dest)
                else
                    @test_throws "cooling differs from its kick calendar" readf(dest..., file)
                    @test H._checkpoint_state(dest...).receiver_history == valid.receiver_history
                    @test H._checkpoint_state(dest...).source_clock == valid.source_clock
                end
            end
        end
    end
end
@testset "Exact chronology after saturation" exact_dry()
@show original impossible[] Sys.maxrss()
@assert impossible[] > 0
end
