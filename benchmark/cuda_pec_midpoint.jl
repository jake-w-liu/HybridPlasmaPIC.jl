# Run in a CUDA project outside MPI. All trajectories are integrated on
# the device. The reference uses continuum or discrete normal modes.
include("cuda_pec_relativistic.jl")
using LinearAlgebra, Random, Statistics
const SOLVE = (atol = 4eps(), rtol = 32eps(), max_iterations = 80)
const LENGTH = 4.0
const SPEED = 2.0
const TIME = 0.5
const PEAK = 2.0^-12

function plasma(n, count, sign, seed)
    dx = LENGTH / n
    p = ParticleSet{1,Float64}(n * count; q = sign, m = 1)
    rng = Xoshiro(seed)
    for i in eachindex(p.weight)
        p.x[1][i] = dx * ((i - 1) ÷ count + (seed == 0 ? 0.5 : rand(rng)))
    end
    p.weight .= dx / count
    return ParticleSet{1,Float64}(
        map(device, p.x),
        map(device, p.v),
        device(p.weight),
        device(p.id),
        device(p.tag),
        p.q,
        p.m,
    )
end

# Infinite-loading mass matrix for uniform positions has stencil
# (1,4,1)/6. Centre sampling has stencil (1,2,1)/4. For a standing
# transverse mode the current term adds two times its eigenvalue.
function frequency(n, seed)
    dx = LENGTH / n
    k = 2sinpi(1 / (2n)) / dx
    mass = seed == 0 ? cospi(1 / (2n))^2 : (2 + cospi(1 / n)) / 3
    return hypot(SPEED * k, sqrt(2mass))
end
function wave(n, steps, count, seed; rel = false, peak = PEAK, schedule = nothing, subcycles = 1)
    h = TIME / steps
    shape = sinpi.((0:n) ./ n)
    ps = [plasma(n, count, s, seed) for s in (-1, 1)]
    st = cuda_yee_pec_em_stepper(
        (n,),
        (LENGTH,),
        ps;
        c = SPEED,
        dt = h,
        implicit = SOLVE,
        variable_dt = schedule !== nothing,
        subcycles,
        relativistic = rel,
        E = (peak * shape, zeros(n + 1)),
    )
    energy0 = cuda_yee_em_host_diagnostics(st).field_energy
    max_ampere = max_force = max_work = 0.0
    iters = 0
    for i = 1:steps
        schedule === nothing ? step!(st) : step!(st, schedule[i])
        d = cuda_yee_em_host_diagnostics(st)
        iters += d.nonlinear.iterations
        max_ampere = max(max_ampere, d.nonlinear.ampere_residual)
        max_force = max(max_force, d.nonlinear.velocity_residual)
        max_work = max(max_work, abs(d.particle_work_defect), abs(d.field_work_defect))
        @test d.nonlinear.scaled_residual <= 1
        @test d.contacts == (0, 0)
        @test max(d.gauss_residual, d.continuity_residual) < 1e-12
    end
    a = cuda_yee_em_host_snapshot(st)
    field = a.fields.E[2] ./ peak
    Ω = frequency(n, seed)
    @test a.time == TIME
    θ = if schedule === nothing
        2steps * subcycles * atan(Ω * h / (2subcycles))
    else
        sum(dt -> 2subcycles * atan(Ω * dt / (2subcycles)), schedule)
    end
    amplitude = dot(field, shape) / sum(abs2, shape)
    error = norm(field - cos(θ) * shape) / norm(shape)
    energy = abs((a.ledger.kinetic + a.ledger.field_energy) / energy0 - 1)
    @test abs(amplitude - cos(SPEED * π / LENGTH * TIME)) > 0.15
    @test maximum(abs, a.fields.B[2]) > 0.2peak
    @test energy < 5e-9
    println((;
        n,
        steps,
        count,
        seed,
        rel,
        peak,
        amplitude,
        error,
        energy,
        iters,
        max_ampere,
        max_force,
        max_work,
    ))
    return (; amplitude, error, energy)
end

function refinements()
    for rel in (false, true)
        truth = reference(2048; rel)
        @test maximum(abs, truth - reference(1024; rel)) < 2e-14
        err = map((2, 4, 8, 16)) do steps
            st = capacitor(8, 1, 0.25, rel; implicit = SOLVE, subcycles = steps)
            step!(st)
            check(st, truth; n = 8, markers = 1, rel)
        end
        rates = log2.(err[1:end-1] ./ err[2:end])
        println((; refinement = :capacitor, rel, err, rates))
        @test all(1.94 .< rates .< 2.06)
        @test last(err) < 4e-5
    end

    for rel in (false, true)
        time = map((4, 8, 16, 32)) do steps
            a = wave(8, steps, 1, 0; rel)
            @test a.error < 1e-7
            abs(a.amplitude - cos(frequency(8, 0) * TIME))
        end
        rates = log2.(time[1:end-1] ./ time[2:end])
        println((; refinement = :time, rel, time, rates))
        @test all(1.94 .< rates .< 2.06)
    end
    # Match the temporal map of the limiting continuum oscillator.
    steps = 64
    omega = hypot(SPEED * π / LENGTH, sqrt(2))
    target = cos(2steps * atan(omega * TIME / (2steps)))
    mesh = map((8, 16, 32, 64)) do n
        a = wave(n, steps, 1, 0)
        @test a.error < 1e-7
        abs(a.amplitude - target)
    end
    rates = log2.(mesh[1:end-1] ./ mesh[2:end])
    println((; refinement = :mesh, mesh, rates))
    @test all(1.94 .< rates .< 2.06)
    counts = (4, 16, 64, 256)
    loading = map(counts) do markers
        errors = [wave(16, 16, markers, seed).error for seed = 49:64]
        sqrt(mean(abs2, errors))
    end
    slope = -cov(log.(collect(counts)), log.(collect(loading))) / var(log.(collect(counts)))
    println((; refinement = :loading, loading, slope))
    @test 0.40 < slope < 0.60
    @test all(diff(collect(loading)) .< 0)
end

if abspath(PROGRAM_FILE) == @__FILE__
    if isempty(ARGS)
        @testset "Cavity capacitor and standing plasma wave" refinements()
    elseif length(ARGS) == 2 && first(ARGS) in ("write", "read")
        @testset "PEC midpoint restart" begin
            for s in (1, 4)
                dir = joinpath(last(ARGS), "stages-$s")
                first(ARGS) == "write" && mkpath(dir)
                histories(first(ARGS), dir; subcycles = s, implicit = SOLVE)
            end
        end
    elseif ARGS == ["--cost"]
        @testset "Matched explicit and implicit capacitor" begin
            for pair = 0:2, n in (8, 256), policy in (:classical, :relativistic)
                for implicit in (isodd(pair) ? (SOLVE, nothing) : (nothing, SOLVE))
                    mktempdir(dir -> costs(n, policy, pair, dir; implicit))
                end
            end
        end
    else
        error("pass --cost, write DIR, read DIR or no arguments")
    end
end
