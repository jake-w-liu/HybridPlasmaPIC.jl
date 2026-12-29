using HybridPlasmaPIC, Test, LinearAlgebra, FFTW, Serialization
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
@assert startswith(pathof(HybridPlasmaPIC), pwd())
@assert Threads.nthreads() == BLAS.get_num_threads() == FFTW.get_num_threads() == 1
@show VERSION pathof(HybridPlasmaPIC)
include(joinpath(pwd(), "test", "models", "support", "radiating_empic.jl"))
include(joinpath(pwd(), "test", "models", "support", "saved_states.jl"))
include(joinpath(pwd(), "benchmark", "source_restart.jl"))
const CAP = Q(2)^-20
const FLAG = only(ARGS)
@assert FLAG in ("baseline", "fixed")
function run_case(variable, periodic, shift)
    calendar = periodic ? (; species_dt = [1 / 4, 0], event_budget = 16) : (;)
    model() = beam(
        calendar;
        variable_dt = variable,
        receiver = (; capacity = CAP, fraction = 3 // 4, cooling_power = CAP),
    )
    orig = model()
    for j = 1:4
        if j == 3 && periodic
            set_empic_schedule!(first(orig); species_dt = [1.0, 0])
        end
        step!(orig...)
    end
    good = H._checkpoint_state(orig...)
    @assert good.receiver_history.before.absorbed.energy == 3CAP / 2
    @assert good.receiver_history.before.released == CAP / 2
    path = shift === :heat ? (:absorbed, :energy) : (:released,)
    bad = put(x -> x - CAP / 12, :receiver_history, :before, path...)(good)
    if shift === :cool
        bad = put(x -> x - CAP / 12, :receiver_history, :before, :absorbed, :energy)(bad)
    end
    before = bad.receiver_history.before
    after = H._empic_receiver_advance(good.receiver, before, good.ledger.last, Q(1 // 4))
    bad = merge(bad, (; receiver_history = (; before, after)))
    @assert !ispow2(denominator(before.absorbed.energy))
    dest = model()
    step!(dest...)
    mktempdir() do directory
        raw = joinpath(directory, "raw")
        arc = joinpath(directory, "arc")
        archive_run(arc, orig...; rng_seed = 42)
        meta = H.load_run(arc).meta
        advance = deepcopy(H._checkpoint_state(orig...))
        step!(orig...)
        for (reader, path) in ((load_checkpoint!, raw), (load_archive!, arc))
            H.save_run(arc, bad, meta)
            serialize(raw, bad)
            if FLAG == "baseline"
                reader(dest..., path)
                report = radiation_ledger(first(dest)).receiver
                @assert report.stored_energy == after.absorbed.energy - after.released
                step!(dest...)
                next = radiation_ledger(first(dest)).receiver
                println(
                    "ACCEPTED ",
                    reader,
                    " ",
                    (
                        variable = variable,
                        periodic = periodic,
                        shift = shift,
                        storage = report.stored_energy / CAP,
                        last = report.last.absorbed.energy / CAP,
                        release = report.total.released / CAP,
                        next = next.stored_energy / CAP,
                    ),
                )
            else
                prior = deepcopy(H._checkpoint_state(dest...))
                @test_throws "radiation receiver totals" reader(dest..., path)
                @test same(prior, H._checkpoint_state(dest...))
                @test !first(dest).busy[]
                println(
                    "REJECTED ",
                    reader,
                    " ",
                    (variable = variable, periodic = periodic, shift = shift),
                )
            end
            H.save_run(arc, advance, meta)
            serialize(raw, advance)
            reader(dest..., path)
            @test same(advance, H._checkpoint_state(dest...))
            step!(dest...)
            @test same(H._checkpoint_state(orig...), H._checkpoint_state(dest...))
        end
    end
end
@testset "Energy history lattice" begin
    for variable in (true, false), periodic in (true, false), shift in (:heat, :cool)
        run_case(variable, periodic, shift)
    end
end
