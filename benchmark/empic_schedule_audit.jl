# Run each command below in a separate Julia process with --startup-file=no -t1.
#   benchmark/empic_schedule_audit.jl measure DIR
#   benchmark/empic_schedule_audit.jl replay DIR
#   benchmark/empic_schedule_audit.jl waves
# DIR should be new for each writer. The same reader can replay multiple writers.
using HybridPlasmaPIC, Serialization, Random, SHA
# Keep the heterogeneous harness cheap to compile. Package kernels use the
# project's normal compiler settings. Each profile gets a complete warm run.
Base.Experimental.@compiler_options optimize = 0 infer = false
const H = HybridPlasmaPIC
Threads.nthreads() == 1 || error("Use one Julia thread")
H.FFTW.set_num_threads(1)
include("source_restart.jl")

ey(s::EMPIC1D) = s.Ey
ey(s::EMPIC) = s.E[2]
bz(s::EMPIC1D) = s.Bz
bz(s::EMPIC) = s.B[3]
set_future!(s::EMPIC1D; opts...) = set_empic1d_schedule!(s; opts...)
set_future!(s::EMPIC; opts...) = set_empic_schedule!(s; opts...)

# Hold the actual electron and ion loads fixed. Split each sign's contiguous
# inventory into independently owned populations without duplicating weight.
const LOADS = (two = (4096,), eight = (1024, 1024, 1024, 1024), uneven = (4063, 32, 1, 0))
const DT = 1 / 64
const PROFILES = [
    (model, policy, load) for model in (EMPIC1D, EMPIC) for
    policy in (:legacy, :dividing, :persistent) for
    load in (policy === :legacy ? (:two,) : keys(LOADS))
]
function build((model, policy, load))
    g = FourierGrid((64,), (4.0,))
    counts = LOADS[load]
    species = ParticleSet{1,Float64}[]
    strides = Int[]
    for (charge, mass, stride) in ((-1, 1, 1), (1, 4, 2))
        offset = 0
        for count in counts
            ps = ParticleSet{1,Float64}(count; q = charge, m = mass)
            for j = 1:count
                ps.weight[j] = 4 / sum(counts)
                ps.x[1][j] = (offset + j - 0.5) * ps.weight[j]
                ps.id[j] = offset + j + (charge > 0 ? sum(counts) : 0)
            end
            offset += count
            push!(species, ps)
            push!(strides, stride)
        end
    end
    settings = (; c = 1, n_sub = 2, shape = CIC())
    if policy === :legacy
        s = model(g, 1; settings..., mobile = true, mi = 4)
        run = (s, species...)
    else
        options =
            policy === :dividing ? (; species_stride = strides) :
            (; species_dt = strides .* (DT / 2), event_budget = 64)
        s = model(g, species; settings..., options...)
        run = (s, species)
    end
    ey(s) .= cospi.((0:63) ./ 32) ./ 64
    init_empic!(run...)
    return run
end

diagnose(s, species) = electromagnetic_diagnostics(s, species)
diagnose(s, e, i) = (
    kinetic = kinetic_energy([e, i]),
    field = em_field_energy(s),
    momentum = total_momentum([e, i]),
)
advance!(run...) = step_empic!(run..., DT / 2)
function change!(run, policy)
    policy === :legacy && return
    s, species = run
    # Save the proposal BEFORE consuming it. For persistent motion an
    # outstanding deadline must survive a change of the field cadence.
    if policy === :dividing
        set_future!(s; n_sub = 3, species_stride = [p.q > 0 ? 1 : 3 for p in species])
    else
        set_future!(s; n_sub = 3, species_dt = [p.q > 0 ? DT : DT / 4 for p in species])
    end
end

stamp(t) = (; ms = t.time * 1000, bytes = t.bytes)
label((model, policy, load)) = string(nameof(model), "-", policy, "-", load)
function measure(profile, directory)
    name = label(profile)
    path = joinpath(directory, name)
    archive = path * ".archive"
    model, policy, load = profile
    setup = @timed build(profile)
    run = setup.value
    step_empic!(run..., DT)
    steps = [stamp(@timed step_empic!(run..., DT)) for _ = 1:7]
    # A half macro leaves a genuine pending ion kick in the persistent case.
    step_empic!(run..., DT / 2)
    change!(run, policy)
    diagnostic = @timed diagnose(run...)
    saved = @timed save_checkpoint(path, run...)
    archived = @timed archive_run(archive, run...; rng_seed = 0, normalization = "epsilon0=c=1")
    fresh = build(profile)
    loaded = @timed load_checkpoint!(fresh..., path)
    other = build(profile)
    restored = @timed load_archive!(other..., archive)
    serialize(path * ".diagnostics", diagnostic.value)
    advance!(run...)
    save_checkpoint(path * ".next", run...)
    return (;
        name,
        setup = stamp(setup),
        steps,
        diagnostic = stamp(diagnostic),
        save = stamp(saved),
        load = stamp(loaded),
        archive = stamp(archived),
        restore = stamp(restored),
        raw_bytes = filesize(path),
        archive_bytes = filesize(archive),
        peak_bytes = Sys.maxrss(),
    )
end
function measure_all(directory)
    mkdir(directory)
    for profile in PROFILES
        measure(profile, directory)
        GC.gc()
        println(measure(profile, directory))
        flush(stdout)
    end
end

function replay_all(directory)
    for profile in PROFILES
        path = joinpath(directory, label(profile))
        saved = deserialize(path)
        after = deserialize(path * ".next")
        report = deserialize(path * ".diagnostics")
        for (restore!, file) in ((load_checkpoint!, path), (load_archive!, path * ".archive"))
            run = build(profile)
            restore!(run..., file)
            same(saved, H._checkpoint_state(run...)) || error("Saved state changed at $file")
            same(report, diagnose(run...)) || error("Diagnostics changed at $file")
            advance!(run...)
            same(after, H._checkpoint_state(run...)) || error("Next step changed at $file")
        end
        println((; name = label(profile), raw = true, archive = true, bytes = filesize(path)))
    end
end

# Cold transverse wave. In units epsilon0=c=1 and L=4, the first harmonic
# has k=pi/2. Each translated lattice gathers and deposits with the CIC
# factor |1-u+u*exp(i*k*dx)|^2. There are no guide fields. The longitudinal
# magnetic force is quadratic in the small initial Ey amplitude.
const AMPLITUDE = 2.0^-20
const K = pi / 2
const PLASMAS = (pair = ((-1, 1, 1.0), (1, 1, 1.0)), unequal = ((-1, 1, 1.0), (2, 8, 0.5)))
const DURATION = 15 / 16

function wave_load(grid::FourierGrid{D}, row, offsets) where {D}
    q, m, density = row
    count = prod(grid.n) * length(offsets)
    p = ParticleSet{D,Float64}(count; q, m)
    p.weight .= density * prod(grid.L) / count
    j = 0
    for I in CartesianIndices(grid.n), u in offsets
        j += 1
        for a = 1:D
            p.x[a][j] = grid.dx[a] * (I[a] - 1 + (a == 1 ? u : 0.5))
        end
    end
    return p
end

# A scalar linear recurrence in eighths of a macro. Compare with the
# actual field and particle solution. These intervals are all dyadic.
function linear_mode(ticks, strides, step, count, rows, form)
    e, b, v = 1.0, 0.0, zeros(2)
    elapsed, previous = 0, 0
    while elapsed < 8count
        gap = minimum(r -> r - mod(elapsed, r), (ticks, strides...))
        gap = min(gap, 8count - elapsed)
        for i = 1:2
            iszero(mod(elapsed, strides[i])) || continue
            q, m, _ = rows[i]
            v[i] += (q / m) * e * step * strides[i] / (iszero(elapsed) ? 16 : 8)
        end
        b += K * e * step * (previous + gap) / 16
        current = sum(rows[i][1] * rows[i][3] * v[i] for i = 1:2)
        e -= step * gap / 8 * (K * b + form * current)
        elapsed += gap
        previous = gap
    end
    return e, b, v
end

function mode(owner, plasma, policy, n, count, offsets)
    model = owner == 0 ? EMPIC1D : EMPIC
    dims = ntuple(a -> a == 1 ? n : 4, max(owner, 1))
    g = FourierGrid(dims, map(_ -> 4.0, dims))
    rows = PLASMAS[plasma]
    species = [wave_load(g, row, offsets) for row in rows]
    step = DURATION / count
    ticks, strides = policy === :dividing ? (2, (4, 8)) : (4, (3, 5))
    opts =
        policy === :dividing ? (; species_stride = [2, 4], n_sub = 4) :
        (; species_dt = step .* [3 / 8, 5 / 8], event_budget = 24, n_sub = 2)
    state = model(g, species; c = 1, shape = CIC(), opts...)
    for I in CartesianIndices(dims)
        ey(state)[I] = AMPLITUDE * cospi(2 * (I[1] - 1) / n)
    end
    init_empic!(state, species)
    for _ = 1:count
        step_empic!(state, species, step)
    end
    # All endpoints lie in the first monotone half-period. No reference
    # frequency participates in recovering the observed frequency.
    projection(f, basis) =
        2sum(I -> f[I] * basis(2 * (I[1] - 1) / n), CartesianIndices(dims)) /
        (length(f) * AMPLITUDE)
    e, b = projection(ey(state), cospi), projection(bz(state), sinpi)
    measured = acos(e) / DURATION
    form = 1 - 4sinpi(1 / n)^2 * sum(x -> x * (1 - x), offsets) / length(offsets)
    susceptibility = sum(q^2 * density / m for (q, m, density) in rows)
    continuous = sqrt(K^2 + susceptibility)
    discrete = sqrt(K^2 + susceptibility * form)
    exact_e, exact_b, exact_v = linear_mode(ticks, strides, step, count, rows, form)
    held_out = max(abs(e - exact_e), abs(b - exact_b))
    for (p, v) in zip(species, exact_v)
        for (j, u) in enumerate(offsets)
            expected = v * (1 - u + u * cospi(2 / n))
            held_out = max(held_out, abs(p.v[2][j] / AMPLITUDE - expected))
        end
    end
    println((;
        owner,
        plasma,
        policy,
        n,
        count,
        markers = length(offsets),
        form,
        measured,
        discrete,
        continuous,
        held_out,
    ))
    return (; measured, discrete, continuous, held_out, susceptibility)
end

function waves()
    failed = String[]
    check(name, ok) = ok || push!(failed, name)
    function observe(args...)
        result = mode(args...)
        check("independent mode $args", result.held_out <= 4e-8)
        return result
    end
    function order(name, errors, goal)
        orders = log2.(errors[1:(end-1)] ./ errors[2:end])
        println((; name, errors, orders))
        check(name, minimum(orders) >= 1.8 && last(errors) <= goal)
    end
    for owner = 0:3, plasma in keys(PLASMAS), policy in (:dividing, :persistent)
        errors = map((15, 30, 60)) do count
            r = observe(owner, plasma, policy, 8, count, [0.0])
            abs(r.measured - r.continuous)
        end
        order("time $owner $plasma $policy", errors, 5e-4)
    end
    for (owner, policy) in ((0, :dividing), (1, :persistent))
        errors = map((8, 16, 32)) do n
            r = observe(owner, :unequal, policy, n, 120, [0.5])
            abs(r.measured - r.continuous)
        end
        order("mesh $owner $policy", errors, 0.004)
        # Random lattice translations shared across cells preserve the single
        # resolved harmonic. Var[u*(1-u)]=1/180, E[u*(1-u)]=1/6.
        n = 8
        gain = 4sinpi(1 / n)^2
        rms = map((2, 8, 32)) do markers
            errors = map(1:12) do seed
                offsets = rand(Xoshiro(0x3052 + seed), markers)
                r = observe(owner, :unequal, policy, n, 120, offsets)
                check("sample $owner $markers $seed", abs(r.measured - r.discrete) <= 5e-5)
                (r.measured^2 - K^2) / r.susceptibility - (1 - gain / 6)
            end
            scale = gain / sqrt(180markers)
            value = sqrt(sum(abs2, errors) / length(errors))
            println((; owner, policy, markers, value, scale, errors))
            check("sample variance $owner $markers", 0.25scale <= value <= 2scale)
            return value
        end
        check("sample refinement $owner", last(rms) < first(rms) / 2)
    end
    println((; failed))
    isempty(failed) || error("Failed wave comparisons")
end

println((;
    julia = VERSION,
    threads = Threads.nthreads(),
    cpu = Sys.CPU_NAME,
    fftw = Base.pkgversion(H.FFTW),
    spectral = Base.pkgversion(H.SpectralOperators),
    script = bytes2hex(sha256(read(@__FILE__))),
))
flush(stdout)
if length(ARGS) == 2 && ARGS[1] == "measure"
    measure_all(ARGS[2])
elseif length(ARGS) == 2 && ARGS[1] == "replay"
    replay_all(ARGS[2])
elseif ARGS == ["waves"]
    waves()
else
    error("Use measure DIR, replay DIR or waves")
end
