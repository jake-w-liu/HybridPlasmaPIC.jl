module CUDAImplicitEMSubsteps

using HybridPlasmaPIC, Test
using Serialization: serialize
import CUDA

CUDA.functional() && CUDA.cuFFT.functional() || error("Physical NVIDIA GPU and cuFFT required")
CUDA.allowscalar(false)

device(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
device(p::ParticleSet{D,T}) where {D,T} = ParticleSet{D,T}(
    map(device, p.x),
    map(device, p.v),
    device(p.weight),
    device(p.id),
    device(p.tag),
    p.q,
    p.m,
)
snapshot(st) = cuda_implicit_em_host_snapshot(st)

function oscillator(n::NTuple{D}, T, shape, n_sub, variable_dt; dt = 1 / 8, empty = false) where {D}
    mobile = ParticleSet{D,T}(empty ? 0 : prod(n); q = -1, m = 1)
    fixed = ParticleSet{D,T}(length(mobile.weight); q = 1, m = 1)
    tracer = ParticleSet{D,T}(empty ? 0 : 2; q = 0, m = 1)
    for (j, ps) in enumerate((mobile, fixed)), i in eachindex(ps.weight)
        ps.weight[i] = 1
        ps.id[i] = i + (j - 1) * prod(n)
        ps.v[2][i] = j == 1 ? 1 / 8 : -3
        for d = 1:D
            ps.x[d][i] = CartesianIndices(n)[i][d] - 1
        end
    end
    # Two uncharged particles traverse several periods in opposite directions.
    for i in eachindex(tracer.weight)
        tracer.weight[i] = 1
        tracer.id[i] = 2prod(n) + i
        for d = 1:D
            tracer.x[d][i] = 1 / 16
            tracer.v[d][i] = (-1)^(d + i) * 512
        end
    end
    return cuda_implicit_empic(
        n,
        T.(n),
        device.([mobile, fixed, tracer]);
        dt,
        n_sub,
        variable_dt,
        shape,
        mobile = (true, false, true),
    )
end

# Mark the resident particle, history and field banks. No accepted array or
# scratch bank should be replaced as the number of completed calls grows.
function banks(s)
    arrays = Any[]
    for f in (s.fields, s.candidate, s.opening, s.interval_opening, s.alternate)
        append!(arrays, (f.E..., f.B..., f.J..., f.Jraw..., f.rho))
    end
    for (p, m) in zip(s.species, s.motion)
        for w in (p, m, m.opening, m.extra.start, m.extra.alternate)
            append!(arrays, (w.x..., w.v...))
        end
        append!(arrays, (m.next..., m.xmid..., m.vmid...))
        for tails in (values(m.offsets)..., m.extra.start.offsets, m.extra.alternate.offsets)
            append!(arrays, tails)
        end
    end
    return sort!(objectid.(arrays))
end

function rotation(n, T, shape, cycles, variable)
    st = init!(oscillator(n, T, shape, cycles, variable))
    single = init!(oscillator(n, T, shape, 1, variable; dt = T(1 / 8) / cycles))
    first = snapshot(st)
    @test first.schema === (variable ? 6 : 5)
    @test first.configuration.n_sub === cycles
    @test first.opening === first.interval_opening === nothing
    @test iszero(cuda_implicit_em_host_diagnostics(st).substep_dt)
    storage = banks(st)
    @test allunique(storage)
    clock = zero(T)
    phase = 0.0
    elapsed = 0 // big(1)
    schedule = variable ? T[1/8, 1/10, 3/16, 1/7] : fill(T(1 / 8), 4)
    for (j, dt) in enumerate(schedule)
        previous = snapshot(st)
        h = dt / cycles
        @test step!(st; dt) === st
        for i = 1:cycles
            step!(single; dt = h)
            clock += h
            phase += 2atan(Float64(h) / 2)
            elapsed += Rational{BigInt}(h)
        end
        a, ref = snapshot(st), snapshot(single)
        @test a.step == j && a.time === clock === ref.time
        @test a.interval === (start = previous.time, prior = j - 1, dt = dt)
        @test isequal(a.interval_opening.species, previous.species)
        @test isequal(a.interval_opening.offsets, previous.offsets)
        for k in (:E, :B, :rho)
            @test isequal(a.interval_opening.fields[k], previous.fields[k])
        end
        for k in (:species, :fields, :opening, :offsets, :latest)
            @test isequal(a[k], ref[k])
        end
        @test isequal(a.species[2], first.species[2])
        @test maximum(abs, a.fields.E[2] .- sin(phase) / 8) < 100eps(T)
        @test maximum(abs, a.species[1].v[2] .- cos(phase) / 8) < 100eps(T)
        for d in eachindex(n), i = 1:2
            x = a.species[3].x[d][i]
            r = a.offsets[3][d][i]
            lifted = iszero(x) && r < 0 ? n[d] : x
            exact = mod(1 // 16 + (-1)^(d + i) * 512elapsed, n[d])
            @test Rational{BigInt}(lifted) + Rational{BigInt}(r) == exact
        end
        report = cuda_implicit_em_host_diagnostics(st)
        @test report.n_sub === cycles && report.substep_dt === h
        @test report.interval === a.interval
        @test report.latest === st.latest
        @test sign.(a.latest.work) == (-1, -1, -1, -1, 1)
        @test sum(report.defects) == a.latest.work[1] + a.latest.work[5]
        @test maximum(abs, report.defects) < prod(n) * 8eps(T)
        @test banks(st) == storage
        @test isequal(snapshot(step!(st; dt = 0)), a)
    end
end

function restart(T, variable)
    cycles = 3
    make(k = cycles; empty = false) = oscillator((5,), T, CIC(), k, variable; empty)
    st = init!(make())
    mktempdir() do dir
        raw = joinpath(dir, "state")
        arc = joinpath(dir, "archive")
        for j = 0:2
            a = snapshot(st)
            save_checkpoint(raw, st)
            archive_run(arc, st; rng_seed = 17)
            dt = variable ? T(1 / (10 + j)) : st.dt
            continued = snapshot(step!(st; dt))
            for (restore!, file) in ((load_checkpoint!, raw), (load_archive!, arc))
                target = make(; empty = true)
                owners = target.owners
                @test restore!(target, file) === target
                @test all(i -> target.species[i] === owners[i], eachindex(owners))
                @test isequal(snapshot(target), a)
                @test isequal(snapshot(step!(target; dt)), continued)
                wrong = init!(make(cycles + 1))
                unchanged = snapshot(wrong)
                @test_throws ArgumentError restore!(wrong, file)
                @test isequal(snapshot(wrong), unchanged)
            end
            iszero(j) && continue
            i = a.interval
            for bad in (
                (; a..., time = nextfloat(a.time)),
                (; a..., schema = variable ? 5 : 6),
                (; a..., interval = (; i..., prior = i.prior + 1)),
                (; a..., interval = (; i..., dt = i.dt / cycles)),
                (; a..., interval_opening = a.opening),
                (; a..., latest = (; a.latest..., work = reverse(a.latest.work))),
            )
                serialize(raw, bad)
                @test_throws ArgumentError load_checkpoint!(st, raw)
                @test isequal(snapshot(st), continued)
            end
            for k in (:interval_opening, :opening)
                bad = deepcopy(a)
                bad[k].species[1].v[2][1] += T(1 / 16)
                serialize(raw, bad)
                @test_throws ArgumentError load_checkpoint!(st, raw)
                @test isequal(snapshot(st), continued)
            end
        end
    end
    init!(st)
    @test snapshot(st).interval_opening === nothing
end

function rollback(T, variable_dt)
    # With a one-iteration budget, v stays fixed and E grows linearly.
    # The undamped velocity error at substep j is (2j-1)h²/16. It first
    # exceeds the unchanged 64-epsilon gate on substep six.
    h = T(T === Float32 ? 7 / 2048 : 5 / 33554432)
    @test 9h^2 / 16 < 64eps(T) < 11h^2 / 16
    function make(cycles)
        p = ParticleSet{1,T}(5; q = -1, m = 1)
        p.x[1] .= 0:4
        p.v[2] .= 1 / 8
        p.weight .= 1
        init!(
            cuda_implicit_empic(
                (5,),
                (T(5),),
                device(p);
                dt = cycles * h,
                n_sub = cycles,
                variable_dt,
                background_charge = 1,
                max_iterations = 1,
            ),
        )
    end
    ref, st = make(1), make(3)
    for _ = 1:5
        step!(ref)
    end
    @test_throws "iteration limit" step!(ref)
    before = snapshot(step!(st))
    bindings = st.bindings
    saved = (st.fields, st.opening, st.interval_opening)
    for _ = 1:2
        @test_throws "iteration limit" step!(st)
        @test isequal(snapshot(st), before)
        @test st.bindings === bindings
        @test saved === (st.fields, st.opening, st.interval_opening)
    end
    if variable_dt
        @test step!(st; dt = 3h / 2) === st
        @test st.step == 2
    end
end

@testset "Neutral tracer on a small spline tail" for (T, n, shape, x) in (
    (Float64, (5, 3), CIC(), 0x1p-600),
    (Float32, (5, 3, 3), PCS(), 2.0f0^-120),
)
    # The small corner weight underflows in Float64. This tracer is
    # stationary while a charged beam needs several nonlinear trials.
    # The neutral row must give identical work, fields and velocities
    # on both alternating trial buffers.
    tail = shape isa CIC ? BigFloat(x)^2 : (BigFloat(x)^3 / 6)^3
    @test tail > 0 && iszero(Float64(tail))
    st = oscillator(n, T, shape, 2, true)
    tracer = last(st.species)
    for d in eachindex(n)
        copyto!(tracer.x[d], T[x, 1/16])
        copyto!(tracer.v[d], T[0, (-1)^d*512])
    end
    init!(st)
    start = snapshot(st)
    ref = init!(oscillator(n, T, shape, 2, true))
    expected = snapshot(step!(ref))
    saved = snapshot(step!(st))
    @test saved.latest.iterations > 1
    @test isequal(saved.latest, expected.latest)
    @test isequal(saved.fields, expected.fields)
    @test isequal(first(saved.species), first(expected.species))
    @test isequal(last(saved.species).v, last(start.species).v)
    @test all(axis -> first(axis) == x, last(saved.species).x)
    mktempdir() do dir
        path = joinpath(dir, "neutral")
        save_checkpoint(path, st)
        next = snapshot(step!(st; dt = T(1 / 16)))
        load_checkpoint!(st, path)
        @test isequal(snapshot(st), saved)
        @test isequal(snapshot(step!(st; dt = T(1 / 16))), next)
    end
end

@testset "Cubic tail in stationary charge and in a neutral tracer" begin
    x, weight = 0x1p-360, 0x1p970
    target = Float64(Rational{BigInt}(x)^3 * Rational{BigInt}(weight) / 6)
    @test iszero(x^3 / 6) && target > floatmin(Float64)
    function build(z)
        positive = ParticleSet{1,Float64}(1)
        negative = ParticleSet{1,Float64}(1; q = -1)
        neutral = ParticleSet{1,Float64}(1; q = 0)
        positive.weight[1] = negative.weight[1] = weight
        positive.x[1][1] = z
        neutral.x[1][1] = x
        neutral.v[2][1] = -0.0
        cuda_implicit_empic(
            (7,),
            (7.0,),
            map(device, [positive, negative, neutral]);
            shape = PCS(),
            dt = 1 / 8,
            mobile = (false, false, true),
        )
    end
    @test_throws ArgumentError init!(build(x))
    st = init!(build(0.0))
    saved = snapshot(st)
    @test all(iszero, saved.fields.rho)
    @test step!(st) === st
    @test only(last(snapshot(st).species).x[1]) == x
    mktempdir() do dir
        file = joinpath(dir, "charge")
        before = snapshot(st)
        stale = deepcopy(saved)
        first(stale.species).x[1][1] = x
        serialize(file, stale)
        @test_throws ArgumentError load_checkpoint!(st, file)
        @test isequal(snapshot(st), before)
    end
end

@testset "Implicit neutral velocity signs on a second trial" for T in (Float32, Float64)
    # The original axial predictor adds the signed zero impulse to
    # the opening velocity. Old files replay that same operation.
    for direction in (-1, 1)
        st = oscillator((3,), T, CIC(), 1, false)
        fill!(first(st.species).v[2], T(direction / 8))
        tracer = last(st.species)
        fill!(tracer.v[1], zero(T))
        fill!(tracer.v[2], -zero(T))
        init!(st)
        s = snapshot(step!(st))
        @test s.latest.iterations > 1
        @test all(isequal(-zero(T)), last(s.opening.species).v[2])
        expected = direction > 0 ? zero(T) : -zero(T)
        @test all(isequal(expected), last(s.species).v[2])
    end
end

@testset "Common implicit particle and Maxwell substeps" begin
    for T in (Float32, Float64), variable in (false, true)
        for (cycles, n, shape) in ((2, (5,), CIC()), (3, (5, 3), TSC()), (4, (5, 3, 3), PCS()))
            rotation(n, T, shape, cycles, variable)
        end
        restart(T, variable)
        rollback(T, variable)
    end
end

@testset "Substep bounds and clock preflight" begin
    for T in (Float32, Float64)
        build(k, h) = cuda_implicit_empic(
            (3,),
            (T(3),),
            device(ParticleSet{1,T}(0; q = -1, m = 1));
            dt = h,
            n_sub = k,
            variable_dt = true,
        )
        for invalid in (-1, 0, true, 1.0, big(typemax(Int)) + 1)
            @test_throws ArgumentError build(invalid, 1)
        end
        @test_throws ArgumentError build(2, 0x1p-79)
        # Even an exact replay of the last three substeps cannot reach
        # a clock in a gap of the first interval's rounded image.
        vacuum = init!(build(3, T(1.5)))
        step!(vacuum)
        step!(vacuum; dt = T(3 / 8))
        record = snapshot(vacuum)
        @test record.interval.start === T(1.5) && record.time === T(1.875)
        interval = (; record.interval..., start = nextfloat(record.interval.start))
        bad = (; record..., interval, time = nextfloat(record.time))
        mktempdir() do dir
            raw = joinpath(dir, "vacuum")
            archive = joinpath(dir, "archive")
            save_checkpoint(raw, vacuum)
            archive_run(archive, vacuum; rng_seed = 17)
            target = build(3, T(1.5))
            load_checkpoint!(target, raw)
            @test isequal(snapshot(target), record)
            serialize(raw, bad)
            @test_throws "impossible CUDA implicit EM first interval" load_checkpoint!(target, raw)
            @test isequal(snapshot(target), record)
            load_archive!(target, archive)
            @test isequal(snapshot(target), record)
            vacuum.time, vacuum.interval = bad.time, interval
            @test_throws "impossible CUDA implicit EM first interval" step!(vacuum; dt = 0)
            @test_throws "impossible CUDA implicit EM first interval" save_checkpoint(raw, vacuum)
            @test_throws "impossible CUDA implicit EM first interval" archive_run(archive, vacuum)
            @test load_archive!(vacuum, archive) === vacuum
            @test isequal(snapshot(vacuum), record)
        end
        huge = init!(build(typemax(Int), 1))
        @test_throws ArgumentError step!(huge)
        @test iszero(huge.step)
        st = init!(build(2, 1))
        @test_throws ArgumentError step!(st; dt = 0x1p-79)
        step!(st; dt = prevfloat(maxintfloat(T)))
        saved = snapshot(st)
        @test st.time + one(T) == maxintfloat(T)
        @test st.time + one(T) + one(T) == maxintfloat(T)
        @test_throws ArgumentError step!(st; dt = 2)
        @test isequal(snapshot(st), saved)
    end
end

end
