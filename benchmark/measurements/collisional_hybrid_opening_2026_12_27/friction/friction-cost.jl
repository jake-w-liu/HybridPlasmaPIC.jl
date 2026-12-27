using HybridPlasmaPIC, Test, Random, Serialization, SHA, Statistics
include(joinpath(pwd(), "test/integrators/support/collisional_hybrid.jl"))

function run(kind)
    g = FourierGrid((4, 3), (2.0f0, 1.8f0))
    species = gas(g)
    physics = kind === :constant ? (; η = 0.02, ηH = 0.001) : (; resistivity = 1e-3)
    closure = kind === :isothermal ? IsothermalElectrons(0.3) : TransportElectrons(7 / 5)
    inner = hybrid(g, closure, PCS(); physics...)
    st = CollisionalHybridStepper(
        inner,
        species;
        COULOMB...,
        TWO_SIDED...,
        dt = 1 / 1024,
        rng = Xoshiro(5),
        coulomb_log = LOGARITHMS,
    )
    init!(st, species)
    step!(st, species, st.dt; NB = 2)
    state = deepcopy(H._checkpoint_state(st, species))
    function batch!()
        for i = 1:8
            step!(st, species, st.dt; NB = 2)
        end
    end
    function digest()
        io = IOBuffer()
        serialize(io, H._checkpoint_state(st, species))
        return bytes2hex(sha256(take!(io)))
    end
    batch!()
    expected = digest()
    if !isempty(ARGS)
        mkpath(only(ARGS))
        serialize(joinpath(only(ARGS), "$kind.bin"), H._checkpoint_state(st, species))
    end
    samples = map(0:9) do trial
        H._restore_checkpoint_state!(st, species, state)
        cost = @timed batch!()
        @assert digest() == expected
        (; microseconds = cost.time * 1e6 / 8, bytes = cost.bytes / 8)
    end
    println((; kind, samples, expected, peak = Sys.maxrss()))
    println((;
        kind,
        us = median(getproperty.(samples[2:end], :microseconds)),
        bytes = median(getproperty.(samples[2:end], :bytes)),
    ))
end
println((; version = VERSION, threads = Threads.nthreads(), cpu = Sys.CPU_NAME))
foreach(run, (:constant, :coulomb, :isothermal))
