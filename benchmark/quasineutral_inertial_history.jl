# Run with "write PATH" and "read PATH" in separate Julia processes.
using HybridPlasmaPIC, LinearAlgebra, Serialization, Test

const H = HybridPlasmaPIC
const DT = 1 / 256
const MASS = 0.25
const MODES = (:free, :scalar, :tensor)
const LEVELS = (16, 32, 64)

function plasma(mode)
    ions = map(1:2) do j
        p = ParticleSet{1,Float64}(4; q = j, m = j + 1)
        for i = 1:4
            p.x[1][i] = i - 1 + (j == 1 ? 1 / 8 : 5 / 16)
            p.weight[i] = (6 + mod(i * j, 4)) / 16
            for c = 1:3
                p.v[c][i] = (mod(5 * i * j + 3 * c, 11) - 5) / 32
            end
        end
        p
    end
    rates = if mode == :tensor
        ((parallel = 0.25, perpendicular = 0.75), (parallel = 0.5, perpendicular = 0.125))
    elseif mode == :scalar
        (0.25, 0.5)
    else
        nothing
    end
    return QuasineutralInertialHybrid(
        YeeGrid((4,), (4.0,); boundaries = (:periodic,)),
        ions;
        shape = TSC(),
        electron_mass = MASS,
        guide_field = 0.75,
        adiabatic_index = 5 / 3,
        magnetic = ([0.25, 0.375, 0.25, 0.125], [-0.25, -0.25, -0.125, -0.125]),
        internal_energy = [0.625, 0.75, 0.8125, 0.6875],
        collision_rates = rates,
    )
end

# The periodic curl sums to zero. Each ion contributes its own mass
# and the mass of its neutralizing electrons to the global momentum.
function momentum(state)
    return ntuple(3) do c
        sum(p -> (p.m + MASS * p.q) * dot(p.weight, p.v[c]), state.particles)
    end
end

function advance!(st, steps)
    for _ = 1:steps
        step!(st, DT)
    end
end

function check(state, opening, mode, steps)
    @test state.step == steps && state.time == DT * steps
    @test minimum(state.internal_energy) > 0
    error = Float64(sum(state.energy) / sum(opening.energy) - 1)
    drift = maximum(abs, momentum(state) .- momentum(opening))
    @test abs(error) <= 1e-12 && drift <= 1e-12
    if mode == :free
        @test iszero(state.last_joule_heating) && iszero(state.cumulative_joule_heating)
    else
        @test state.cumulative_joule_heating >= state.last_joule_heating > 0
    end
    if mode == :tensor
        for (receipt, heat) in (
            (state.tensor_drag.last, state.last_joule_heating),
            (state.tensor_drag.cumulative, state.cumulative_joule_heating),
        )
            @test iszero(receipt.electron_work + receipt.ion_work + heat)
        end
    end
    return (; error, drift)
end

function encoded_bytes(value)
    io = IOBuffer()
    serialize(io, value)
    return position(io)
end

bits(x) = ndigits(denominator(x); base = 2)

# A lossless storage experiment for just the six cumulative rationals.
# Preserve all three independently checked works and every impulse.
function pack(values)
    common = lcm(map(denominator, values)...)
    numerators = map(x -> numerator(x) * div(common, denominator(x)), values)
    return common, numerators
end

function unpack((common, numerators))
    return map(x -> x // common, numerators)
end

function history(state, mode)
    joule = state.cumulative_joule_heating
    data = (last_bits = bits(state.last_joule_heating), joule_bits = bits(joule))
    mode == :tensor || return data
    t = state.tensor_drag.cumulative
    pairs = ((joule, t.electron_work, t.ion_work), t.ion_impulse)
    packed = map(pack, pairs)
    @test map(unpack, packed) == pairs
    return merge(
        data,
        (;
            work_bits = bits(t.electron_work),
            independent = encoded_bytes(pairs),
            shared = encoded_bytes(packed),
        ),
    )
end

# Convert the two private history records to tuples to compare all of
# their fields, including the arrays in the replay witness, by value.
function comparable(saved)
    haskey(saved, :tensor_drag) || return saved
    t = saved.tensor_drag
    witness = ntuple(i -> getfield(t.opening, i), nfields(t.opening))
    return merge(saved, (tensor_drag = (t.last, t.cumulative, witness),))
end

function run_writer(path, mode, levels)
    st = plasma(mode)
    opening = quasineutral_inertial_state(st)
    previous = 0
    sizes = Int[]
    for steps in levels
        block = @timed advance!(st, steps - previous)
        sample = @timed quasineutral_inertial_state(st)
        state = sample.value
        balance = check(state, opening, mode, steps)
        info = history(state, mode)
        name = joinpath(path, "$mode-$steps")
        raw = @timed save_checkpoint(name * ".raw", st)
        archive = @timed archive_run(name * ".arc", st; rng_seed = 0)
        push!(sizes, filesize(name * ".raw"))
        cost(t) = (seconds = t.time, bytes = t.bytes)
        println((;
            mode,
            steps,
            count = steps - previous,
            info...,
            balance...,
            raw = last(sizes),
            archive = filesize(name * ".arc"),
            costs = map(cost, (; block, sample, raw, archive)),
            peak = Int(Sys.maxrss()),
        ))
        previous = steps
        flush(stdout)
    end
    if length(levels) > 1
        ratio = last(sizes) / first(sizes)
        println((; mode, ratio, screen = ratio <= 1.5))
    end
end

function run_reader(path, mode)
    start, finish = LEVELS[end-1], last(LEVELS)
    name = joinpath(path, "$mode-$start")
    source = comparable(deserialize(name * ".raw"))
    expected = comparable(deserialize(joinpath(path, "$mode-$finish.raw")))
    for (reader, suffix) in ((load_checkpoint!, ".raw"), (load_archive!, ".arc"))
        st = plasma(mode)
        load = @timed reader(st, name * suffix)
        @test isequal(comparable(H._checkpoint_state(st)), source)
        resumed = @timed advance!(st, finish - start)
        @test isequal(comparable(H._checkpoint_state(st)), expected)
        println((;
            mode,
            suffix,
            load_time = load.time,
            load_bytes = load.bytes,
            resume_time = resumed.time,
            resume_bytes = resumed.bytes,
        ))
        flush(stdout)
    end
end

function main()
    length(ARGS) == 2 || error("Expected write PATH or read PATH")
    task, path = ARGS
    println((;
        VERSION,
        cpu = Sys.CPU_NAME,
        threads = Threads.nthreads(),
        blas = BLAS.get_num_threads(),
    ))
    @testset "Quasineutral work history" begin
        if task == "write"
            mkpath(path)
            mktempdir() do work
                foreach(mode -> run_writer(work, mode, (2,)), MODES)
            end
            foreach(mode -> run_writer(path, mode, LEVELS), MODES)
        elseif task == "read"
            foreach(mode -> run_reader(path, mode), MODES)
        else
            error("Expected write PATH or read PATH")
        end
    end
    println((; peak = Int(Sys.maxrss())))
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    main()
end
