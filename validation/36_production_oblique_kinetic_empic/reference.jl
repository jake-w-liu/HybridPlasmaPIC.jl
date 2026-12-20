# Independent continuum reference. This file uses LinearAlgebra and elementary
# Gaussian moments, and reads neither a production field nor the mode fitter.
const _KEMPIC_C = 8.0
const _KEMPIC_GUIDE = 0.28
const _KEMPIC_SIGMA = 1.0
const _KEMPIC_WAVENUMBER_UNIT = 0.075
const _KEMPIC_RULES = ((12.0, 12, 12), (16.0, 24, 16))
const _KEMPIC_I3 = Matrix{Float64}(I, 3, 3)

_kempic_k(mode) = [_KEMPIC_WAVENUMBER_UNIT * mode[1], _KEMPIC_WAVENUMBER_UNIT * mode[2], 0.0]

function _kempic_orbit_rule(k, guide, cutoff, panels, order)
    # Gauss–Legendre on panels in u = sigma*|kparallel|*t.
    coupling = [j / sqrt(4j^2 - 1) for j = 1:(order-1)]
    rule = eigen(SymTridiagonal(zeros(order), coupling))
    alpha = _KEMPIC_SIGMA * abs(k[2])
    alpha > 0 || throw(ArgumentError("the kinetic reference requires nonzero kparallel"))
    scale = cutoff / panels / (2alpha)
    times = Float64[]
    kernels = NTuple{9,Float64}[]
    displacements = NTuple{3,Float64}[]
    for panel = 1:panels, j in eachindex(rule.values)
        t = (2panel - 1 + rule.values[j]) * scale
        # q/m = -1 and B0 = guide*ey. R maps v(0) to v(-t).
        theta = -guide * t
        sine, cosine = sincos(theta)
        rotation = [cosine 0.0 sine; 0.0 1.0 0.0; -sine 0.0 cosine]
        a =
            _KEMPIC_SIGMA *
            [k[1] * t * sinc(theta / pi), k[2] * t, k[1] * t * (theta / 2) * sinc(theta / (2pi))^2]
        weight = 2abs2(rule.vectors[1, j]) * scale * exp(-sum(abs2, a) / 2)
        kernel = weight * (_KEMPIC_I3 - a * transpose(a)) * transpose(rotation)
        push!(times, t)
        push!(kernels, ntuple(i -> kernel[i], 9))
        push!(displacements, ntuple(i -> weight * a[i], 3))
    end
    return (; cutoff, alpha, times, kernels, displacements)
end

function _kempic_maxwell(k, omega, rule)
    C = zeros(ComplexF64, 3, 3)
    dC = similar(C)
    fill!(dC, 0)
    for (t, kernel) in zip(rule.times, rule.kernels)
        oscillation = exp(im * omega * t)
        for i in eachindex(C)
            term = oscillation * kernel[i]
            C[i] += term
            dC[i] += im * t * term
        end
    end
    M =
        omega^2 * _KEMPIC_I3 +
        _KEMPIC_C^2 * (k * transpose(k) - dot(k, k) * _KEMPIC_I3) +
        im * omega * C
    dM = 2omega * _KEMPIC_I3 + im * (C + omega * dC)
    return (; C, M, dM)
end

function _kempic_longitudinal(k, frame, omega, rule)
    response = _kempic_maxwell(k, omega, rule)
    M = transpose(frame) * response.M * frame
    dM = transpose(frame) * response.dM * frame
    block = M[2:3, 2:3]
    abs(det(block)) > 1e-8 * max(1.0, opnorm(block, Inf)^2) ||
        error("kinetic reference has a singular transverse block")
    transverse = block \ M[2:3, 1]
    derivative = block \ (dM[2:3, 1] - dM[2:3, 2:3] * transverse)
    residual = M[1, 1] - sum(M[1, 2:3] .* transverse)
    slope = dM[1, 1] - sum(dM[1, 2:3] .* transverse + M[1, 2:3] .* derivative)
    return (; residual, slope, transverse, response)
end

function _kempic_root(k, frame, rule, seed)
    omega = seed
    for _ = 1:20
        data = _kempic_longitudinal(k, frame, omega, rule)
        abs(data.residual) <= 5e-13 && return omega
        isfinite(data.slope) && abs(data.slope) > 1e-9 ||
            error("kinetic reference branch derivative is unresolved")
        correction = data.residual / data.slope
        accepted = false
        for shrink = 0:8
            trial = omega - correction / (1 << shrink)
            if 0.85 < real(trial) < 1.8 &&
               -0.35 < imag(trial) < 0.0 &&
               abs(_kempic_longitudinal(k, frame, trial, rule).residual) < abs(data.residual)
                omega = trial
                accepted = true
                break
            end
        end
        accepted || error("kinetic reference Newton step left the warm Langmuir branch domain")
    end
    error("kinetic reference iteration limit reached")
end

function _kempic_continuation(k, frame, setting)
    seed = complex(sqrt(1 + 3 * (_KEMPIC_SIGMA * norm(k))^2), -0.08)
    return map(0:16) do j
        guide = _KEMPIC_GUIDE * (j / 16)
        rule = _kempic_orbit_rule(k, guide, setting...)
        root = _kempic_root(k, frame, rule, seed)
        (j == 0 || abs(root - seed) < 0.06) ||
            error("kinetic reference discontinuity during guide-field continuation")
        seed = root
        (; guide, root)
    end
end

function _kempic_conductivity_tail(k, omega, rule)
    u = rule.cutoff
    beta = abs(imag(omega)) / rule.alpha
    lambda = u - beta
    lambda > 0 || error("kinetic reference has an unresolved Gaussian tail")
    q = 1 + (k[1] / k[2])^2
    # Use |a|^2 <= q*u^2 and bound the Gaussian beyond u by its tangent exponent.
    envelope = exp(-u^2 / 2 + beta * u) / rule.alpha
    return envelope * ((1 + q * u^2) / lambda + 2q * u / lambda^2 + 2q / lambda^3)
end

# Both light-wave poles near one signed vacuum frequency. The guide field splits
# them by under one percent, so the second search divides the first root out.
function _kempic_light_poles(k, direction, rule)
    start = complex(direction * sqrt(1 + _KEMPIC_C^2 * dot(k, k)))
    roots = ComplexF64[]
    for _ = 1:2
        omega = start
        converged = false
        for _ = 1:40
            response = _kempic_maxwell(k, omega, rule)
            factors = lu(response.M; check = false)
            converged = !issuccess(factors)
            converged && break
            slope = tr(factors \ response.dM) - sum(root -> inv(omega - root), roots; init = 0.0im)
            omega -= inv(slope)
            converged = abs(inv(slope)) <= 1e-13 * abs(omega)
            converged && break
        end
        # Cyclotron damping of these waves is near 1e-8, so they persist through a run.
        converged && abs(omega - start) < 0.02 * abs(start) && abs(imag(omega)) < 1e-6 ||
            error("kinetic reference did not resolve a light-wave pole")
        push!(roots, omega)
    end
    abs(roots[1] - roots[2]) > 1e-3 || error("kinetic reference light-wave poles coincide")
    return roots
end

# Transverse starting fields that excite no light wave. The particles start with a
# longitudinal displacement of unit field and the velocity -J of the damped pole.
# The Laplace transform of Maxwell's equations from that state is M*E(omega) = S.
# A light wave with left null vector l has an amplitude proportional to l'S, and
# the four transverse field components are chosen so that all four products vanish.
function _kempic_starting_fields(k, frame, E, B, J, rule)
    none = zeros(ComplexF64, 3)
    forcing(omega, e, b) = im * omega * e - im * _KEMPIC_C^2 * cross(k, b)
    rows = zeros(ComplexF64, 4, 4)
    amplitudes = zeros(ComplexF64, 4)
    poles = vcat(_kempic_light_poles(k, 1, rule), _kempic_light_poles(k, -1, rule))
    for (j, omega) in enumerate(poles)
        response = _kempic_maxwell(k, omega, rule)
        left = svd(response.M).U[:, 3]'
        displaced = zeros(ComplexF64, 3)
        for (t, displacement) in zip(rule.times, rule.displacements)
            displaced .+= exp(im * omega * t) .* displacement
        end
        current = norm(k) * displaced + response.C * J
        amplitudes[j] = left * (forcing(omega, E, B) - im * omega * current)
        for c = 1:2
            rows[j, c] = left * forcing(omega, frame[:, c+1], none)
            rows[j, c+2] = left * forcing(omega, none, frame[:, c+1])
        end
    end
    shift = -(rows \ amplitudes)
    norm(rows * shift + amplitudes, Inf) <= 1e-12 ||
        error("kinetic reference could not cancel the launched light waves")
    return (;
        E = E + frame[:, 2:3] * shift[1:2],
        B = B + frame[:, 2:3] * shift[3:4],
        poles,
        shift,
    )
end

function _kempic_reference(mode)
    k = _kempic_k(mode)
    frame = hcat(k / norm(k), [-k[2], k[1], 0.0] / norm(k), [0.0, 0.0, 1.0])
    low, high = map(setting -> _kempic_continuation(k, frame, setting), _KEMPIC_RULES)
    quadrature_shift = maximum(abs(a.root - b.root) for (a, b) in zip(low, high))
    quadrature_shift <= 5e-9 || error("kinetic reference quadrature refinement did not agree")
    imag(last(high).root) < -0.015 || error("kinetic reference does not resolve physical damping")
    rule = _kempic_orbit_rule(k, _KEMPIC_GUIDE, last(_KEMPIC_RULES)...)
    function polarization(direction)
        omega = direction == 1 ? last(high).root : -conj(last(high).root)
        data = _kempic_longitudinal(k, frame, omega, rule)
        E = frame * vcat(1.0 + 0im, -data.transverse)
        B = cross(k, E) / omega
        J = data.response.C * E
        null_defect = norm(data.response.M * E, Inf)
        tail = _kempic_conductivity_tail(k, omega, rule)
        null_defect <= 2e-10 && tail <= 1e-14 && all(isfinite, vcat(E, B, J)) ||
            error("kinetic reference failed its complete Maxwell row or tail gate")
        start = _kempic_starting_fields(k, frame, E, B, J, rule)
        return (; omega, E, B, J, start_E = start.E, start_B = start.B, null_defect, tail)
    end
    return (;
        k,
        low,
        high,
        quadrature_shift,
        forward = polarization(1),
        backward = polarization(-1),
    )
end
