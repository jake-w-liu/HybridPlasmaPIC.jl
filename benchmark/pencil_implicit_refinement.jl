# Separate temporal, spatial, marker quadrature and sampling errors of
# a self-consistent standing wave on 2, 4 or 8 distributed CPU pencils.
# Run as described in docs/DISTRIBUTED_IMPLICIT_EM.md.
using HybridPlasmaPIC, Random, Test
import LinearAlgebra, MPI, PencilArrays, PencilFFTs

ensure_mpi_initialized!()
const COMM = MPI.COMM_WORLD
const RANK = Int(MPI.Comm_rank(COMM))
const RANKS = Int(MPI.Comm_size(COMM))
RANKS in (2, 4, 8) || error("use 2, 4 or 8 ranks")
const L = (1.5, 8.0, 2.5)
const K = 2π / L[2]
const A = 1 / 8
const C = 2.0
const TOL = 1e-11
const SAMPLES = 48
isempty(ARGS) || error("this experiment takes no arguments")

largest(x) = MPI.Allreduce(x, max, COMM)
total(x) = MPI.Allreduce(x, +, COMM)
function record(row)
    if RANK == 0
        println(row)
        flush(stdout)
    end
end

# The circular polarization lies in the (z,x) plane and varies along y.
# Each offset represents a complete translated plane in every longitudinal cell.
shape(n) = (3, n, 5)
mode(j, n, sign) = cispi(2sign * j / n)
cic_factor(a, n, sign) = 1 - a + a * mode(1, n, sign)
response(offsets, n) = sum(a -> abs2(cic_factor(a, n, 1)), offsets) / length(offsets)
uniform_response(n) = 1 - 2sinpi(1 / n)^2 / 3
frequency(r) = sqrt((C * K)^2 + r)
phase_increment(r, steps) = 2atan(frequency(r) / (2steps))

function make(n, offsets, sign)
    cells = CartesianIndices(shape(n))
    dx = L ./ shape(n)
    grid = distributed_fourier_grid(shape(n), L; process_grid = (2, RANKS ÷ 2))
    function population(q, fractions)
        m = length(fractions)
        ids = (RANK+1):RANKS:(length(cells)*m)
        ps = ParticleSet{3,Float64}(length(ids); q, m = 1)
        for (p, id) in enumerate(ids)
            cell, layer = fldmod1(id, m)
            i, j, k = Tuple(cells[cell]) .- 1
            ps.x[1][p] = i * dx[1]
            ps.x[2][p] = (j + fractions[layer]) * dx[2]
            ps.x[3][p] = k * dx[3]
            ps.weight[p] = prod(dx) / m
            ps.id[p] = id
        end
        return ps
    end
    species = [population(-1, offsets), population(1, [0.0])]
    state = distributed_implicit_empic(
        grid,
        species;
        mobile = [true, false],
        c = C,
        nonlinear_atol = TOL,
        nonlinear_rtol = 0,
        memory = 5,
    )
    ex, _, ez = map(PencilArrays.global_view, state.fields.E)
    for i in CartesianIndices(ex)
        e = A * mode(i[2] - 1, n, sign)
        ez[i], ex[i] = real(e), imag(e)
    end
    return init!(state, species)
end

# Reconstruct all three components, the orbit endpoints and both midpoint currents.
# Compare in units of A. For spatial refinement alone use the pointwise force.
function errors(state, n, offsets, sign, steps, r, phase; point = false, reverse_b = false)
    w = frequency(r)
    e, b = cos(phase), sign * K * sin(phase) / w
    jmid = r * (sin(phase) + sin(phase - phase / steps)) / (2w)
    function field_error(field, amplitude)
        x, y, z = map(PencilArrays.global_view, field)
        err = 0.0
        for i in CartesianIndices(x)
            expected = amplitude * mode(i[2] - 1, n, sign)
            err = max(err, abs(complex(z[i], x[i]) / A - expected), abs(y[i] / A))
        end
        return largest(err)
    end
    f = state.fields
    electric = field_error(f.E, e)
    magnetic = field_error(f.B, reverse_b ? -b : b)
    current = max(field_error(f.J, jmid), field_error(f.Jraw, jmid))
    cells = CartesianIndices(shape(n))
    dx = L ./ shape(n)
    position = velocity = 0.0
    ps = state.owners[1]
    for p in eachindex(ps.id)
        cell, layer = fldmod1(Int(ps.id[p]), length(offsets))
        i, j, k = Tuple(cells[cell]) .- 1
        a = offsets[layer]
        factor = point ? mode(a, n, sign) : cic_factor(a, n, sign)
        force = factor * mode(j, n, sign)
        expected = -force * sin(phase) / w
        drift = -A * force * (1 - cos(phase)) / w^2
        v = complex(ps.v[3][p], ps.v[1][p])
        velocity = max(velocity, abs(v / A - expected), abs(ps.v[2][p] / A))
        target = (i * dx[1] + imag(drift), (j + a) * dx[2], k * dx[3] + real(drift))
        for d = 1:3
            distance = rem(ps.x[d][p] - target[d], L[d], RoundNearest)
            position = max(position, abs(distance) / A)
        end
    end
    return (electric, magnetic, largest(velocity), largest(position), current)
end

function run_steps(state, steps)
    newton = linear = residuals = 0
    for _ = 1:steps
        step!(state, state.owners, 1 / steps)
        report = state.last_report
        newton += report.newton_iterations
        linear += report.linear_iterations
        residuals += report.residual_evaluations
    end
    return (; newton, linear, residuals)
end

function trial(n, offsets, sign, steps; seed = 0)
    m = length(offsets)
    MPI.Barrier(COMM)
    setup = @timed make(n, offsets, sign)
    state = setup.value
    MPI.Barrier(COMM)
    solve = @timed run_steps(state, steps)
    MPI.Barrier(COMM)
    diagnostics = @timed implicit_em_diagnostics(state)
    d = diagnostics.value
    r = response(offsets, n)
    phase = steps * phase_increment(r, steps)
    exact = errors(state, n, offsets, sign, steps, r, phase)
    # Signed work and the kinetic increment should agree with the independently
    # predicted transfer over the last step, including a reversal of its sign.
    energy = A^2 * prod(L) / 2
    kinetic(t) = r * (sin(t) / frequency(r))^2
    transfer = kinetic(phase) - kinetic(phase - phase_increment(r, steps))
    q = d.last_report
    work = (q.delta_kinetic, -q.delta_field, q.particle_work, q.raw_work, q.current_work)
    signed = map(x -> Float64(x) / energy, work)
    work_error = maximum(x -> abs(x - transfer), signed)
    energy_error = max(abs(d.total / energy - 1), abs(d.kinetic / energy - kinetic(phase)))
    @test maximum(exact) <= 2e-7
    @test max(work_error, energy_error) <= 2e-8
    @test d.particle_charge == 0 && d.current_time_offset == -1 / (2steps)
    @test state.time[] == 1 && state.step[] == steps
    @test max(q.velocity_residual, q.electric_residual, q.magnetic_residual) <= TOL
    @test max(q.gauss, q.continuity, q.magnetic_divergence) <= 256eps()
    @test total(length(state.owners[1].id)) == prod(shape(n)) * m
    @test total(length(state.owners[2].id)) == prod(shape(n))
    charge =
        largest(maximum(a -> maximum(abs, parent(a)), (state.fields.rho_n, state.fields.rho_np1)))
    @test charge <= 2e-8
    duration = map(t -> largest(t.time), (setup, solve, diagnostics))
    bytes = map(t -> largest(t.bytes), (setup, solve, diagnostics))
    peak = largest(Int(Sys.maxrss()))
    cost = (; solve.value..., duration, bytes, peak)
    record((; n, m, sign, steps, seed, r, exact, charge, signed, work_error, energy_error, cost))
    return state
end

function convergence(axis, levels, sign)
    errors_by_level = map(levels) do value
        n = axis == :space ? value : 9
        m = axis == :markers ? value : 1
        steps = axis == :time ? value : 4
        offsets = [(j - 0.5) / m for j = 1:m]
        state = trial(n, offsets, sign, steps)
        point = axis == :space
        r = point ? 1.0 : axis == :markers ? uniform_response(n) : response(offsets, n)
        phase = axis == :time ? frequency(r) : steps * phase_increment(r, steps)
        err = errors(state, n, offsets, sign, steps, r, phase; point)
        if point && value == first(levels)
            # At this resolution neglecting the CIC pair, deleting the current
            # and changing the magnetic sign produce three distinct failures.
            @test err[1] > 1e-2
            vacuum = steps * phase_increment(0.0, steps)
            @test errors(state, n, offsets, sign, steps, 0.0, vacuum)[1] > 0.1
            coupled = response(offsets, n)
            actual = steps * phase_increment(coupled, steps)
            wrong = errors(state, n, offsets, sign, steps, coupled, actual; reverse_b = true)
            @test wrong[2] > 0.5
        end
        return err[1:3]
    end
    for i = 2:length(levels)
        orders = log.(errors_by_level[i-1] ./ errors_by_level[i]) ./ log(levels[i] / levels[i-1])
        record((; axis, sign, level = levels[i], errors = errors_by_level[i-1:i], orders))
        @test all(p -> 1.85 < p < 2.15, orders)
    end
end

# Invert the one-step midpoint rotation using the measured projection of E.
# Uniform subcell offsets give a known expectation, variance and fourth moment.
function noise(m)
    n = 9
    deviations = map(1:SAMPLES) do sample
        seed = 340000 + 100m + sample
        offsets = rand(Xoshiro(seed), m)
        state = trial(n, offsets, 1, 1; seed)
        ex, _, ez = map(PencilArrays.global_view, state.fields.E)
        projection = 0.0
        for i in CartesianIndices(ex)
            projection += real(complex(ez[i], ex[i]) * conj(mode(i[2] - 1, n, 1)))
        end
        e = total(projection) / (A * prod(shape(n)))
        observed = 4(1 - e) / (1 + e) - (C * K)^2
        @test abs(observed - response(offsets, n)) <= 2e-7
        return observed - uniform_response(n)
    end
    variance = 4sinpi(1 / n)^4 / (45m)
    mean_error = sum(deviations) / SAMPLES
    mse = sum(abs2, deviations) / SAMPLES
    mean_se = sqrt(variance / SAMPLES)
    mse_se = variance * sqrt((2 - 6 / (7m)) / SAMPLES)
    record((; m, deviations, variance, mean_error, mean_se, mse, mse_se, rms = sqrt(mse)))
    @test abs(mean_error) <= 3.5mean_se
    @test abs(mse - variance) <= 3.5mse_se
    return sqrt(mse)
end

@testset "Cold wave on $RANKS CPU pencils" begin
    @test largest(Threads.nthreads()) == largest(LinearAlgebra.BLAS.get_num_threads()) == 1
    record((;
        RANKS,
        VERSION,
        cpu = Sys.CPU_NAME,
        threads = Threads.nthreads(),
        blas = LinearAlgebra.BLAS.get_num_threads(),
        mpi = MPI.MPI_LIBRARY_VERSION_STRING,
        versions = pkgversion.((MPI, PencilArrays, PencilFFTs, HybridPlasmaPIC.FFTW)),
        spectral = pkgversion(HybridPlasmaPIC.SpectralOperators),
    ))
    # Warm all timed calls before measuring a trajectory.
    warm = make(9, [0.5], 1)
    run_steps(warm, 1)
    implicit_em_diagnostics(warm)
    for sign in (-1, 1)
        convergence(:time, (4, 8, 16), sign)
        convergence(:space, (9, 17, 33), sign)
        convergence(:markers, (1, 2, 4, 8), sign)
    end
    rms = map(noise, (1, 4, 16))
    order = log(rms[1] / rms[3]) / log(16)
    record((; rms, order))
    @test 0.2 < order < 0.8
    MPI.Barrier(COMM)
end
