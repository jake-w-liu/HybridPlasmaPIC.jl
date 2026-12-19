# Per-case peak-memory observation for the G9 Yee workloads. Each case runs in
# a fresh Julia process. On Linux, getrusage in a child starts from its parent's
# resident size, so the peak there comes from /proc/self/status. A zero-step
# child isolates package load/compilation/warmup; the run child adds repeated
# complete steps.
# The delta is an allocator
# high-water observation: stock BigInt/Rational loops also raise the process
# peak while RSS later plateaus, so this is not a leak proof or an acceptance
# threshold.
#
#   julia --project=. benchmark/yee_peak_memory.jl
#
# See benchmark/yee_coupled_steps.jl for the allocation/timing campaign.

using HybridPlasmaPIC, Printf

function ordinary(::Type{T}, model, transverse) where {T}
    g = YeeGrid((8,), (one(T),))
    ps = ParticleSet{1,T}(2; q = T(0.3), m = T(1.2))
    ps.x[1] .= T[0.34, 0.63]
    ps.weight .= T[0.02, 0.03]
    ps.v[1] .= T[0.012, -0.017]
    config = (;
        shape = YeeTriangularCloud(T(0.19)),
        background_charge = T(-0.015),
        left_plate_charge = T(0.01),
    )
    st =
        model === :longitudinal ? YeeLongitudinalPIC(g; config...) :
        YeeElectromagneticPIC(g; config..., c = T(0.7))
    if transverse
        ps.v[2] .= T[0.04, -0.02]
        ps.v[3] .= T[-0.03, 0.025]
        for i = 1:9
            x = T(i - 1) / 8
            st.fields.E[2][i] = T(0.04) * sinpi(x)
            st.fields.E[3][i] = T(0.03) * sinpi(2x)
        end
        st.fields.E[2][end] = st.fields.E[3][end] = zero(T)
        st.fields.B[2] .= T(0.025)
        st.fields.B[3] .= T(-0.02)
    end
    init!(st, ps)
    return st, ps, T(0.002)
end

function peak_bytes()
    Sys.islinux() || return Int(Sys.maxrss())
    line = only(filter(startswith("VmHWM:"), readlines("/proc/self/status")))
    _, value, unit = split(line)
    unit == "kB" || error("Unexpected unit in $line")
    return 1024 * parse(Int, value)
end

function child(profile::AbstractString, steps::Int)
    T = Float64
    model, transverse = if profile == "longitudinal"
        :longitudinal, false
    elseif profile == "em_zero"
        :electromagnetic, false
    elseif profile == "em_nonzero"
        :electromagnetic, true
    else
        error("unknown profile $profile")
    end
    st, ps, dt = ordinary(T, model, transverse)
    step!(st, ps, dt)
    step!(st, ps, dt)
    GC.gc()
    for _ = 1:steps
        step!(st, ps, dt)
    end
    GC.gc()
    peak = peak_bytes()
    println("PEAK ", profile, " ", steps, " ", peak)
    return nothing
end

function observe(profile::AbstractString, steps::Int)
    root = dirname(@__DIR__)
    command = `$(Base.julia_cmd()) --startup-file=no --project=$root $(@__FILE__) --child $profile $steps`
    output = read(command, String)
    line = last(filter(startswith("PEAK "), split(output, '\n')))
    fields = split(line)
    return parse(Int, fields[4])
end

if length(ARGS) == 3 && ARGS[1] == "--child"
    child(ARGS[2], parse(Int, ARGS[3]))
else
    profiles = ("longitudinal", "em_zero", "em_nonzero")
    steps = 10_000
    println("Yee per-case peak memory (fresh process, zero-step baseline, bytes)")
    println("="^88)
    @printf("%-14s %8s %14s %14s %12s\n", "profile", "steps", "baseline_peak", "run_peak", "delta")
    for profile in profiles
        baseline = observe(profile, 0)
        measured = observe(profile, steps)
        @printf(
            "%-14s %8d %14d %14d %12d\n",
            profile,
            steps,
            baseline,
            measured,
            measured - baseline,
        )
    end
end
