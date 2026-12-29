using HybridPlasmaPIC, LinearAlgebra, FFTW, Test, Serialization
@assert startswith(pathof(HybridPlasmaPIC), pwd()) && VERSION >= v"1.13"
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
@show VERSION pathof(HybridPlasmaPIC) Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads()
include(joinpath(pwd(), "test/models/support/radiating_empic.jl"))
include(joinpath(pwd(), "test/models/support/saved_states.jl"))
const CAP = Q(2)^-20
function calendar(active, variable_dt, receiver)
    species = [
        particles((reim(START)..., 0); q = -1),
        particles((reim(START)..., 0); q = -1),
        particles((0, 0, 0); q = 1),
    ]
    for j = 1:2
        j == active || fill!(species[j].weight, 0)
    end
    mobile, relativistic = [true, true, false], true
    background_charge = active == 0 ? -DENSITY : 0.0
    inner = EMPIC(
        grid(),
        species;
        c = C,
        mobile,
        relativistic,
        background_charge,
        species_dt = [1.0, 1 / 4, 0.0],
        event_budget = 16,
    )
    foreach(fill!, (inner.E[1], inner.E[2], inner.B[3]), (reim(SEED)..., B))
    tank = receiver ? (; capacity = CAP, cooling_power = CAP) : nothing
    st = RadiatingEMPICStepper(
        inner,
        species;
        dt = 1 / 4,
        radiation_coefficients = (DRAG, DRAG, 0),
        variable_dt,
        radiation_receiver = tank,
    )
    return init!(st, species), species
end
function probe(active, variable, receiver, mode)
    run = calendar(active, variable, receiver)
    n = active == 0 ? 1 : 4
    for _ = 1:n
        step!(run...)
    end
    good = H._checkpoint_state(run...)
    reference = calendar(active, variable, receiver)
    for _ = 1:(n+1)
        step!(reference...)
    end
    expected = H._checkpoint_state(reference...)
    @test good.ledger.last.energy == 0
    @test active == 0 || all(k -> k.species == 2, good.inner.event_phase.report.kicks)
    bad = deepcopy(good)
    if receiver
        @test good.receiver_history.before.released == CAP / 2
        @test good.receiver_history.after.released == 3CAP / 4
        for phase in (:before, :after)
            bad = put(
                x -> x - CAP * (1 // 4 + (variable ? Q(2)^-54 : 0)),
                :receiver_history,
                phase,
                :released,
            )(
                bad,
            )
        end
    else
        for phase in (:last, :total)
            bad = put(x -> x + 1, :ledger, phase, :energy)(bad)
        end
    end
    mktempdir() do dir
        raw = joinpath(dir, "raw")
        arc = joinpath(dir, "archive")
        archive_run(arc, run...; rng_seed = 14)
        metadata = H.load_run(arc).meta
        clean_raw, clean_arc = joinpath(dir, "valid"), joinpath(dir, "reference")
        serialize(clean_raw, good)
        H.save_run(clean_arc, good, metadata)
        for damaged in (false, true)
            item = damaged ? bad : good
            serialize(raw, item)
            H.save_run(arc, item, metadata)
            for (path, readstate) in ((raw, load_checkpoint!), (arc, load_archive!))
                dest = calendar(active == 1 ? 2 : active, variable, receiver)
                step!(dest...)
                before = H._checkpoint_state(dest...)
                caught = false
                try
                    readstate(dest..., path)
                catch err
                    err isa ArgumentError || rethrow()
                    @show err
                    caught = true
                end
                @show active variable receiver damaged readstate caught
                @test caught == (damaged && mode == "fixed")
                if caught
                    @test isequal(H._checkpoint_state(dest...), before)
                    readstate(dest..., path == raw ? clean_raw : clean_arc)
                    step!(dest...)
                    @test isequal(H._checkpoint_state(dest...), expected)
                else
                    d = radiation_ledger(first(dest))
                    @show Float64(d.last.energy)
                    receiver && @show Float64(d.receiver.stored_energy / CAP)
                    @test isequal(d.total, item.ledger.total)
                    if !damaged
                        @test isequal(H._checkpoint_state(dest...), good)
                        step!(dest...)
                        @test isequal(H._checkpoint_state(dest...), expected)
                    end
                end
            end
        end
    end
end
@testset "Persistent radiation requires a positive weight" begin
    for variable in (false, true)
        probe(0, variable, false, only(ARGS))
        probe(1, variable, false, only(ARGS))
        probe(1, variable, true, only(ARGS))
    end
end
