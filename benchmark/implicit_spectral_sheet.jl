# julia --startup-file=no --threads=1,0 --project=... benchmark/implicit_spectral_sheet.jl cpu
# Replace cpu with cuda to run the identical experiment on one NVIDIA device.
module SpectralSheet

using HybridPlasmaPIC, LinearAlgebra, Random, Test

const DEVICE = ARGS == ["cuda"]
DEVICE || ARGS == ["cpu"] || error("choose cpu or cuda")
@assert Threads.nthreads() == BLAS.get_num_threads() == 1
if DEVICE
    import CUDA
    CUDA.functional() && CUDA.cuFFT.functional() || error("NVIDIA GPU and cuFFT required")
    CUDA.allowscalar(false)
    @show CUDA.name(CUDA.device()) pkgversion(CUDA)
end
@assert !any(m.Initialized() for (k, m) in Base.loaded_modules if k.name == "MPI")
@show VERSION Sys.CPU_NAME pathof(HybridPlasmaPIC)

const ATOL = DEVICE ? 64eps() : 1e-12
function record(row)
    println(row)
    flush(stdout)
end
include("support/implicit_spectral_sheet.jl")

function particles(a)
    p = length(a)
    rows = [ParticleSet{1,Float64}(p; q, m = 1) for q in (-1, 1)]
    for (j, ps) in enumerate(rows)
        ps.x[1] .= a
        ps.weight .= L / p
        ps.id .= (j - 1) * p .+ (1:p)
    end
    rows[1].v[1] .= velocity.(a)
    return rows
end

if DEVICE
    resident(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
    resident(p::ParticleSet{1,T}) where {T} = ParticleSet{1,T}(
        map(resident, p.x),
        map(resident, p.v),
        resident(p.weight),
        resident(p.id),
        resident(p.tag),
        p.q,
        p.m,
    )
    function setup(n, order, a, h, tol)
        init!(
            cuda_implicit_empic(
                (n,),
                (L,),
                map(resident, particles(a));
                dt = h,
                shape = SHAPES[order],
                mobile = (true, false),
                c = 2,
                nonlinear_atol = tol,
            ),
        )
    end
    advance(st, h) = step!(st; dt = h)
    function readback(st)
        d = cuda_implicit_em_host_diagnostics(st)
        snap = cuda_implicit_em_host_snapshot(st)
        r = d.latest
        build(
            snap.fields,
            snap.fields.rho,
            snap.opening.fields.rho,
            snap.species,
            d.step,
            d.time,
            r.work,
            d.defects,
            (r.velocity, r.ampere, r.faraday),
            (r.gauss, r.magnetic_divergence, r.continuity),
        )
    end
else
    function setup(n, order, a, h, tol)
        ps = particles(a)
        st = ImplicitEMPICStepper(
            FourierGrid((n,), (L,)),
            SHAPES[order],
            ps;
            mobile = [true, false],
            c = 2,
            nonlinear_rtol = 0,
            nonlinear_atol = tol,
        )
        return init!(st, ps)
    end
    advance(st, h) = step!(st, st.owners, h)
    function readback(st)
        r = implicit_em_diagnostics(st, st.owners).last_report
        work = (r.delta_kinetic, r.particle_work, r.raw_work, r.current_work, r.delta_field)
        build(
            st.fields,
            st.fields.rho_np1,
            st.fields.rho_n,
            st.owners,
            st.step[],
            st.time[],
            work,
            r.defects,
            (r.velocity_residual, r.electric_residual, r.magnetic_residual),
            (r.gauss, r.magnetic_divergence, r.continuity),
        )
    end
end
function build(f, rho, previous, ps, step, time, work, defects, residuals, constraints)
    @test sum(defects) == work[1] + work[5]
    @test all(
        iszero,
        (
            f.B...,
            Base.tail(f.E)...,
            Base.tail(f.J)...,
            Base.tail(f.Jraw)...,
            Base.tail(ps[1].v)...,
            ps[2].v...,
        ),
    )
    return (;
        x = copy(ps[1].x[1]),
        v = copy(ps[1].v[1]),
        fixed = copy(ps[2].x[1]),
        e = copy(f.E[1]),
        rho = copy(rho),
        prior = copy(previous),
        j = copy(f.J[1]),
        raw = copy(f.Jraw[1]),
        work = Float64.(work),
        residual = maximum(residuals),
        constraint = maximum(constraints),
        step,
        time,
    )
end

# No particle travels half the box, so the shortest displacement from the
# initial label is its lift. This also checks the orientation at the seam.
function run(n, order, a, steps; op = nothing, tol = ATOL, h = 1 / steps)
    st = setup(n, order, a, h, tol)
    ref = (; x = a, v = velocity.(a))
    raw_error = defect = discrepancy = 0.0
    local final
    for i = 1:steps
        advance(st, h)
        op === nothing && i < steps && continue
        b = readback(st)
        @test b.step == i && b.time == i * h
        @test b.fixed == a && all(x -> 0 <= x < L, b.x)
        @test b.residual <= tol && b.constraint <= 256eps()
        x = a + rem.(b.x - a, L, RoundNearest)
        final = (; b..., x)
        op === nothing && break
        initial = ref
        ref = discrete(op, initial.x, initial.v, h)
        for key in (:x, :v, :e, :rho, :j, :raw, :work)
            err = maximum(abs, getproperty(final, key) .- getproperty(ref, key))
            @test err <= 256tol
            discrepancy = max(discrepancy, err)
        end
        if i == 1 && steps == 4
            # Wrong electron force sign or loss of the DC mode.
            @test maximum(abs, final.v + ref.v - 2initial.v) > 0.01
            @test abs(sum(final.e) / n) > 0.01
        end
        change = b.rho - op.rho(initial.x)
        @test maximum(abs, b.prior - op.rho(initial.x)) <= 256tol
        @test maximum(abs, op.D * b.e - b.rho) <= 256eps()
        @test maximum(abs, b.rho - b.prior + h * (op.D * b.j)) <= 256eps()
        @test maximum(abs, change + h * (op.D * b.j)) <= 256tol
        raw_error = max(raw_error, maximum(abs, change + h * (op.D * b.raw)))
        defect = b.work[3] - b.work[4]
        @test sign(defect) == sign(ref.work[3] - ref.work[4])
    end
    if op !== nothing
        @test maximum(final.x) > L
        @test raw_error > 1e-5
        @test abs(sum(final.e) / n - sum(final.x - a) / length(a)) < 256tol
        record((; order, steps, tol, raw_error, defect, discrepancy))
    end
    return final
end

# Remove the leading time error on each mesh. On the finest mesh repeat
# with half the step and triple the markers in separate experiments.
extrapolate(a, b) = map((x, y) -> (4y - x) / 3, state(a), state(b))
function mesh_study(order)
    m = order == 1 ? 64 : 16
    levels = (9, 17, 33)
    data = map(levels) do n
        a = centers(n * m)
        b = run(n, order, a, 8)
        c = run(n, order, a, 16)
        result = extrapolate(b, c)
        err = errors(result, continuum(n, a))
        @test maximum(result[4]) > 0.1 && minimum(result[4]) < -0.2
        if n == last(levels)
            d = run(n, order, a, 32)
            fast = extrapolate(c, d)
            triple = centers(3n * m)
            many = extrapolate(run(n, order, triple, 8), run(n, order, triple, 16))
            nested = (many[1][2:3:end], many[2][2:3:end], many[3], many[4])
            @test triple[2:3:end] == a
            time_fraction = errors(result, fast) ./ err
            load_fraction = errors(result, nested) ./ err
            record((; order, n, m, time_fraction, load_fraction))
            @test maximum(time_fraction) < 0.01 && maximum(load_fraction) < 0.05
        end
        return err
    end
    convergence(:mesh, order, levels, data)
end

# Project the raw current onto the fundamental sine. For iid positions
# each marker contributes g = 2 V(a) times the interpolated sine at a.
# Its population mean is the fundamental of the cardinal spline.
function sampling(order)
    n = 9
    S = 48
    h = 2.0^-15
    mode = [sinpi(2j / n) for j = 0:n-1]
    target = A * sinc(1 / n)^(order + 1)
    function moments(m)
        a = centers(m)
        g = 2 .* velocity.(a) .* (weights(n, order, a)' * mode)
        return sum(g) / m, sum(abs2, g .- target) / m, sum(x -> (x - target)^4, g) / m
    end
    μ, variance, fourth = moments(n * 16384)
    @test abs(μ - target) <= 1e-8
    @test maximum(abs, moments(n * 8192) .- (μ, variance, fourth)) <= 1e-8
    ns = (64, 256, 1024)
    noise = map(ns) do p
        seed = 18340000 + p
        dev = map(1:S) do i
            a = L .* rand(Xoshiro(seed + i), p)
            result = run(n, order, a, 1; h)
            observed = -2dot(result.raw, mode) / n
            response(x, v) = 2dot(v, weights(n, order, x)' * mode) / p
            v0 = velocity.(a)
            initial = response(a, v0)
            reconstructed = response((a + result.x) / 2, (v0 + result.v) / 2)
            @test abs(observed - reconstructed) <= 256eps()
            @test abs(observed - initial) <= h
            return observed - target
        end
        mean = sum(dev) / S
        mse = sum(abs2, dev) / S
        expected = variance / p
        moment4 = (fourth + 3(p - 1) * variance^2) / p^3
        se = (sqrt(expected / S), sqrt((moment4 - expected^2) / S))
        @test abs(mean) <= 4se[1] + h
        @test abs(mse - expected) <= 4se[2] + 2h * sum(abs, dev) / S + h^2
        record((; order, p, seed, S, mean, mse, expected, se, rms = sqrt(mse)))
        return sqrt(mse)
    end
    slope = log(first(noise) / last(noise)) / log(last(ns) / first(ns))
    record((; order, noise, slope))
    @test 0.25 < slope < 0.75
end

function checkpoint(path, st)
    DEVICE ? save_checkpoint(path, st) : save_checkpoint(path, st, st.owners)
end
function restore(st, path)
    DEVICE ? load_checkpoint!(st, path) : load_checkpoint!(st, st.owners, path)
end
function history(st)
    DEVICE && return cuda_implicit_em_host_snapshot(st)
    f = st.fields
    r = st.last_report
    return (
        (f.E, f.B, f.J, f.Jraw, f.rho_n, f.rho_np1),
        map(p -> (p.x, p.v, p.id, p.tag, p.weight, p.q, p.m), st.owners),
        st.time[],
        st.step[],
        st.last_dt[],
        ntuple(i -> getfield(r, i), fieldcount(typeof(r))),
    )
end
function cost_trial(order, n, m, steps, path)
    a = centers(n * m)
    h = 1 / steps
    init = @timed setup(n, order, a, h, ATOL)
    st = init.value
    solve = @timed for _ = 1:steps
        advance(st, h)
    end
    diagnostics(s) =
        DEVICE ? cuda_implicit_em_host_diagnostics(s) : implicit_em_diagnostics(s, s.owners)
    diag = @timed diagnostics(st)
    current = readback(st)
    x = a + rem.(current.x - a, L, RoundNearest)
    err = errors((x, current.v, current.e, current.rho), continuum(n, a))
    @test maximum(err) < 0.002
    save = @timed checkpoint(path, st)
    other = setup(n, order, a, h, ATOL)
    load = @timed restore(other, path)
    @test isequal(readback(other), current)
    @test isequal(history(other), history(st))
    for s in (st, other)
        advance(s, h)
    end
    @test isequal(readback(other), readback(st))
    @test isequal(history(other), history(st))
    function receipt(s)
        d = diagnostics(s)
        DEVICE && return d
        r = d.last_report
        return (; d..., last_report = ntuple(i -> getfield(r, i), fieldcount(typeof(r))))
    end
    @test isequal(receipt(other), receipt(st))
    measurements = (init, solve, diag, save, load)
    seconds = map(x -> x.time, measurements)
    allocations = map(x -> x.bytes, measurements)
    return (; order, n, m, steps, err, seconds, allocations, peak = Sys.maxrss())
end
function cost(order)
    mktempdir() do dir
        for repeat = 0:3
            result = cost_trial(order, 33, 64, 16, joinpath(dir, "state-$repeat"))
            repeat > 0 && record((; repeat, result...))
        end
    end
end

@testset "Nonlinear cold electron sheets" begin
    for order = 1:3
        @testset "order $order" begin
            time_study(order)
            mesh_study(order)
            sampling(order)
            cost(order)
        end
    end
end
end
