# Diagnose the magnetic amplitude in case 48 without sampling noise.
#   julia --project=. benchmark/hybrid_collision_order.jl
#
# First repeat the actual HybridStepper field step with one marker per ion species
# per cell and the conditional mean of each scattering step. Then propagate the same
# helical wave by scalar arithmetic, independent of the particle and field code.
# Neither calculation replaces the seeded case or its acceptance limits.
include("../validation/48_collision_split_order/run.jl")

const H = HybridPlasmaPIC
const WAVE = _SPLIT_FAMILIES.hybrid
const DX = 2π / WAVE.k / _SPLIT_SETTING.cells
const SHAPE = cos(WAVE.k * DX / 2)
const IONS = _split_plasma(:hybrid)
const GYRO = IONS.q ./ IONS.m
const SUBCYCLES = 4 # _split_step! in case 48

# For Takizuka–Abe the tangent of the half angle is a standard normal
# times sqrt(variance). The relative velocity loses a fraction
# E[1 - cos(angle)] = E[2 variance Z² / (1 + variance Z²)] on average.
# Gauss–Hermite quadrature for the standard normal uses the probabilists'
# Hermite recurrence, with off-diagonal entries sqrt(1), sqrt(2), ...
function gaussian_loss(variance, nodes)
    @assert 0 < variance <= 1
    rule = eigen(SymTridiagonal(zeros(nodes), sqrt.(1:(nodes-1))))
    return sum(eachindex(rule.values)) do i
        square = variance * rule.values[i]^2
        abs2(rule.vectors[1, i]) * (2square / (1 + square))
    end
end

# At this amplitude each cell keeps one pair below the speed floor.
# No calls into the collision kernel enter this control.
function mean_collision!(inner, ions, decay, lag; direct = false)
    iszero(lag) || H._collisional_hybrid_shift!(inner, ions, lag)
    a, b = ions
    for j in eachindex(a.weight)
        for ps in ions
            @assert floor(Int, ps.x[1][j] / DX) == j - 1
        end
        @assert sum(c -> abs2(a.v[c][j] - b.v[c][j]), 1:3) < 1
        for c = 1:3
            loss = decay * (a.v[c][j] - b.v[c][j]) / (a.m + b.m)
            a.v[c][j] -= b.m * loss
            b.v[c][j] += a.m * loss
        end
    end
    H._hybrid_integer_moments!(inner, ions)
    H._carried_ohms_law!(inner)
    direct || iszero(lag) || H._collisional_hybrid_shift!(inner, ions, -lag)
end

function field_history(run, intervals; direct = false)
    setting = (; _SPLIT_SETTING..., per_cell = 1)
    state, ions = _split_model(:hybrid, run, setting, maximum(intervals), 1)
    inner = state.inner
    losses = map(intervals) do h
        duration = run.two_sided ? h / 2 : h
        rate_time = setting.rate * duration
        run.angle_law === :exact_mean && return -expm1(-rate_time)
        @assert run.angle_law === :takizuka_abe
        return gaussian_loss(rate_time / 2, 96)
    end
    return map(setting.times) do time
        for _ = 1:round(Int, 1 / sum(intervals)), (h, loss) in zip(intervals, losses)
            run.two_sided && mean_collision!(inner, ions, loss, inner.last_dt[] / 2; direct)
            H._step_hybrid!(inner, ions, h, SUBCYCLES, nothing, direct)
            mean_collision!(inner, ions, loss, run.two_sided ? h / 2 : 0.0)
            H._hybrid_integer_moments!(inner, ions)
            H._carried_ohms_law!(inner)
            H._recenter_carried_E!(inner, ions, h)
        end
        @assert inner.time[] ≈ time
        _split_amplitude(:hybrid, state) / setting.amplitude
    end
end

# Helical components are y + iz. In the unit guide field the frozen Boris kick
# is the Cayley rotation around the electric drift. The electric field at a
# particle has a second shape factor after the moment deposit.
current(v) = SHAPE * IONS.density * sum(IONS.q .* v)
electric(B, v) = im * SHAPE * (WAVE.k * B + current(v))
euler(v, E, h) = v .+ (h .* GYRO) .* (E .- im .* v)
function rotate(v, E, h)
    t = (im * h / 2) .* GYRO
    return ((1 .- t) .* v .+ (h * E) .* GYRO) ./ (1 .+ t)
end
predict(B, v, h) = electric(B, euler(v, electric(B, v), h / 2))

# At frozen current, B + current/k satisfies y' = i k² y. Each RK4 substep
# multiplies it by the fourth-degree Taylor polynomial of exp(z).
function magnetic(B, v, h)
    z = im * WAVE.k^2 * h / SUBCYCLES
    gain = 1 + z + z^2 / 2 + z^3 / 6 + z^4 / 24
    offset = current(v) / WAVE.k
    return gain^SUBCYCLES * (B + offset) - offset
end

function scatter(v, gain)
    centre = sum(IONS.m .* v) / sum(IONS.m)
    return centre .+ gain .* (v .- centre)
end

# One-sided collisions act only on the carried velocities, after B has
# advanced. The first kick includes the Euler prime.
function carried_history(h)
    B, v = 0.0im, (1.0 + 0im, 0.0im)
    E = electric(B, v)
    v = euler(v, E, -h / 2)
    return map(_SPLIT_SETTING.times) do _
        for _ = 1:round(Int, 1 / h)
            middle = rotate(v, E, h)
            B = magnetic(B, middle, h)
            v = scatter(middle, exp(-_SPLIT_SETTING.rate * h))
            E = predict(B, v, h)
        end
        B
    end
end

# Two independent controls on velocity centering. A direct half kick removes
# the inverse Boris map followed by a kick across two intervals. Retaining the
# synchronous closing E makes the next forward phase map exactly undo the last
# backward map. Both controls keep the same closing predictor and field solve.
function linear_history(intervals; direct = false, retain = false, gaussian = false)
    B, v, previous = 0.0im, (1.0 + 0im, 0.0im), 0.0
    E = electric(B, v)
    gains = map(intervals) do h
        rate_time = _SPLIT_SETTING.rate * h / 2
        gaussian ? 1 - gaussian_loss(rate_time / 2, 48) : exp(-rate_time)
    end
    return map(_SPLIT_SETTING.times) do _
        for _ = 1:round(Int, 1 / sum(intervals)), (h, gain) in zip(intervals, gains)
            opening = scatter(rotate(v, E, previous / 2), gain)
            force = electric(B, opening)
            if direct
                middle = rotate(opening, force, h / 2)
            elseif iszero(previous)
                middle = rotate(euler(opening, force, -h / 2), force, h)
            else
                carried = rotate(opening, force, -previous / 2)
                middle = rotate(carried, force, (previous + h) / 2)
            end
            B = magnetic(B, middle, h)
            closing = scatter(rotate(middle, predict(B, middle, h), h / 2), gain)
            E = electric(B, closing)
            v = rotate(closing, E, -h / 2)
            retain || (E = predict(B, v, h))
            previous = h
        end
        B
    end
end

# Isolate splitting error by solving both subflows exactly on the same grid.
function exact_split(intervals)
    A = _split_generator(:hybrid, WAVE.k, DX, 0.0)
    C = _split_generator(:hybrid, WAVE.k, DX, _SPLIT_SETTING.rate) - A
    state = ComplexF64[0, 1, 0]
    return map(_SPLIT_SETTING.times) do _
        for _ = 1:round(Int, 1 / sum(intervals)), h in intervals
            half = exp(h / 2 * C)
            state = half * exp(h * A) * half * state
        end
        first(state)
    end
end

function diagnose()
    (; rate, times, amplitude) = _SPLIT_SETTING
    reference = _split_reference(:hybrid, WAVE.k, DX, rate, times)
    relative(x, y = reference) = norm(x - y) / norm(reference)
    for name in (:two_sided, :unequal)
        run = _SPLIT_RUNS[name]
        for step in run.steps
            intervals = step .* run.pattern
            measured = field_history(run, intervals)
            predicted = linear_history(intervals)
            mismatch = relative(measured, predicted)
            forward = field_history(run, intervals; direct = true)
            expected = linear_history(intervals; direct = true)
            direct_mismatch = relative(forward, expected)
            println((;
                name,
                step,
                intervals,
                field = relative(measured),
                linear = relative(predicted),
                mismatch,
                exact = relative(exact_split(intervals)),
                direct = relative(forward),
                direct_mismatch,
                retain = relative(linear_history(intervals; retain = true)),
                both = relative(linear_history(intervals; direct = true, retain = true)),
            ))
            # The transverse linearization drops cubic terms. Allow also for the
            # absolute field roundoff divided by the initial wave amplitude.
            @assert mismatch <= 128 * (amplitude^2 + eps() / amplitude)
            @assert direct_mismatch <= 128 * (amplitude^2 + eps() / amplitude)
        end
    end
    # Use exactly the seeded intervals for the two first-order controls.
    # One further halving measures the drift of each finite-step slope.
    for name in (:one_sided, :takizuka_abe)
        run = _SPLIT_RUNS[name]
        steps = (run.steps..., last(run.steps) / 2)
        errors = map(steps) do h
            measured = field_history(run, (h,); direct = run.two_sided)
            predicted =
                run.two_sided ? linear_history((h,); direct = true, gaussian = true) :
                carried_history(h)
            mismatch = relative(measured, predicted)
            @assert mismatch <= 128 * (amplitude^2 + eps() / amplitude)
            println((;
                name,
                step = h,
                field = relative(measured),
                linear = relative(predicted),
                mismatch,
            ))
            relative(predicted)
        end
        order = log2(errors[end-2] / errors[end-1])
        finer_order = log2(errors[end-1] / errors[end])
        println((; name, order, finer_order))
    end
end

diagnose()
