# Integer clocks for collection schemas 1 and 2. Use one Julia thread.
using HybridPlasmaPIC, Random, Serialization
const H = HybridPlasmaPIC
H.FFTW.set_num_threads(1)

# Exhaust all possible preimages of the target neighborhood. A smaller opening
# cannot reach it by monotonicity. Larger openings already exceed all targets.
function direct(T)
    low, high = prevfloat(one(T), 256), nextfloat(one(T), 24)
    accepted = refused = 0
    for k = 1:12, count = 1:16
        h = k * eps(T) / 4
        @assert foldl((x, _) -> x + h, 1:count; init = low) < prevfloat(one(T), 24)
        legal = Set{T}()
        for offset = -256:24
            x = nextfloat(one(T), offset)
            for i = 1:count
                x + h > x || break
                x += h
                i == count && push!(legal, x)
            end
        end
        for offset = -24:24
            time = nextfloat(one(T), offset)
            @assert time <= high
            valid = time in legal
            @assert H._empic_dividing_history((), count * h, h, time) == valid
            valid ? (accepted += 1) : (refused += 1)
        end
    end
    println((; T, accepted, refused))
end

function random_origins(T)
    rng = Xoshiro(0x5227)
    accepted = 0
    for _ = 1:10000
        count = rand(rng, 1:1024)
        e = rand(rng, (exponent(floatmin(T))+16):(exponent(floatmax(T))-4))
        full = ldexp(one(T) + rand(rng, T), e)
        fast = full / count
        time = ldexp(full, rand(rng, -precision(T):precision(T)))
        valid = true
        for _ = 1:count
            if !(time < time + fast < T(Inf))
                valid = false
                break
            end
            time += fast
        end
        valid || continue
        @assert H._empic_dividing_history((fast, full), full, fast, time)
        accepted += 1
    end
    println((; T, nonzero_origins = accepted))
end

function largest(T)
    # All additions of 2^-p are exact up to the p-bit endpoint at one.
    m = 1 << precision(T)
    f() = H._empic_dividing_history((one(T),), one(T), T(1 / m), one(T))
    @assert f()
    sample = @timed f()
    println((; T, m, sample.time, sample.bytes))
end

function makepair(model, T)
    g = FourierGrid((4,), (T(4),))
    p = [ParticleSet{1,T}(4; q) for q in (-1, 1)]
    for ps in p
        ps.x[1] .= (0:3) .+ 0.25
    end
    st = model(g, p; n_sub = 2, species_stride = [1, 2], c = 1)
    (model === EMPIC1D ? st.Ey : st.E[2]) .= 1 / 4
    init_empic!(st, p)
    return st, p
end

function witness(model, T)
    mktempdir() do dir
        f = joinpath(dir, "raw")
        st, p = makepair(model, T)
        step_empic!(st, p, 1 / 4)
        save_checkpoint(f, st, p)
        saved = deserialize(f)
        t = saved.time
        h = eps(t) / 16
        @assert prevfloat(t) + h < t
        edited = (; saved..., last_dt = 2h, last_sub_dt = h, last_species_dt = T[h, 2h])
        serialize(f, edited)
        b, q = makepair(model, T)
        try
            load_checkpoint!(b, q, f)
        catch err
            err isa ArgumentError && occursin("no admissible stride", err.msg) || rethrow()
            println((; model, T, t, h, rejected = true))
            return
        end
        diag = electromagnetic_diagnostics(b, q)
        step_empic!(st, p, 1 / 4)
        step_empic!(b, q, 1 / 4)
        error = maximum(abs, p[2].v[2] - q[2].v[2])
        println((; model, T, t, h, diag.last_species_dt, velocity_error = error))
    end
end

for T in (Float32, Float64)
    for model in (EMPIC1D, EMPIC)
        witness(model, T)
    end
    if isempty(ARGS)
        direct(T)
        random_origins(T)
        largest(T)
    end
end
