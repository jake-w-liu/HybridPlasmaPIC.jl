# Parallel circular Vlasov–Maxwell response with two isotropic Maxwellians.
# The quadrature primitive is shared with the electrostatic case. This
# reference reads no particle state, measured history, or mode fitter.
if !isdefined(@__MODULE__, :_eskd_rule)
    include(joinpath(@__DIR__, "..", "37_production_electrostatic_kinetic_damping", "reference.jl"))
end

const _MWH_LENGTH = Float64(pi)
const _MWH_MODE = 1
const _MWH_K = 2pi * _MWH_MODE / _MWH_LENGTH
const _MWH_C = 1.0
const _MWH_GUIDE = 1.0
const _MWH_SIGMA = 1 / 16
const _MWH_MASSES = (16, 64)
const _MWH_RULES = ((20.0, 96, 12), (24.0, 144, 16))
const _MWH_THERMAL_STEPS = 16
const _MWH_REFERENCE_SHIFT = 1e-8
const _MWH_REFERENCE_RESIDUAL = 1e-9

function _mwh_plasma(ion_mass, electron_sigma = _MWH_SIGMA)
    return (
        (q = -1.0, m = 1.0, n = 1.0, sigma = electron_sigma),
        (q = 1.0, m = Float64(ion_mass), n = 1.0, sigma = _MWH_SIGMA / sqrt(ion_mass)),
    )
end

_mwh_gyro(s) = s.q * _MWH_GUIDE / s.m
_mwh_plasma2(s) = s.n * s.q^2 / s.m

# For the plus helicity and exp(i*k*x-i*omega*t), the transverse orbit response
# is G_s = int_0^inf exp(i*(omega-Omega_s)*t-(k*sigma_s*t)^2/2) dt. The
# Gaussian makes this continuation valid below the real omega axis.
function _mwh_response(species, omega, rule)
    a = _MWH_K * species.sigma
    zeta = (omega - _mwh_gyro(species)) / a
    G = dG = zero(ComplexF64)
    for (u, w) in zip(rule.nodes, rule.weights)
        term = w * exp(im * zeta * u - u^2 / 2)
        G += term
        dG += u * term
    end
    G /= a
    dG *= im / a^2
    return (; G, dG)
end

function _mwh_dispersion(plasma, omega, rule)
    vacuum = omega^2 - (_MWH_K * _MWH_C)^2
    value, derivative = vacuum, 2omega
    scale = 1 + abs(vacuum)
    for s in plasma
        response = _mwh_response(s, omega, rule)
        term = im * omega * _mwh_plasma2(s) * response.G
        value += term
        derivative += im * _mwh_plasma2(s) * (response.G + omega * response.dG)
        scale += abs(term)
    end
    return (; value, derivative, scale)
end

function _mwh_tail(species, omega, rule)
    a = _MWH_K * species.sigma
    beta = max(0.0, -imag(omega)) / a
    cutoff = rule.cutoff
    cutoff > beta || error("whistler response tail has no decaying bound")
    return abs(omega) * _mwh_plasma2(species) * exp(-cutoff^2 / 2 + beta * cutoff) /
           (a * (cutoff - beta))
end

function _mwh_cold(ion_mass)
    plasma = _mwh_plasma(ion_mass)
    # D(-s) strictly increases for 0<s<1: the derivative of its electron
    # pole is >=1 and the magnitude of the opposing ion derivative is <=1.
    response(s) =
        s^2 - (_MWH_K * _MWH_C)^2 - s * sum(p -> _mwh_plasma2(p) / (s + _mwh_gyro(p)), plasma)
    low, high = 0.0, prevfloat(_MWH_GUIDE)
    response(low) < 0 && response(high) > 0 || error("cold whistler root is not bracketed")
    for _ = 1:56
        middle = (low + high) / 2
        if response(middle) < 0
            low = middle
        else
            high = middle
        end
    end
    return -(low + high) / 2
end

_mwh_inside(omega) = -1 < real(omega) < -0.25 && -0.18 < imag(omega) <= 0

function _mwh_root(plasma, seed, rule)
    omega = ComplexF64(seed)
    _mwh_inside(omega) || error("whistler continuation seed is outside the branch box")
    for _ = 1:40
        data = _mwh_dispersion(plasma, omega, rule)
        isfinite(data.value) && isfinite(data.derivative) && !iszero(data.derivative) ||
            error("whistler dispersion derivative is unresolved")
        correction = data.value / data.derivative
        if abs(correction) <= 2e-12 * abs(omega)
            return (;
                omega,
                residual = abs(data.value) / data.scale,
                derivative = abs(data.derivative),
            )
        end
        accepted = false
        for shrink = 0:10
            trial = omega - correction / (1 << shrink)
            if _mwh_inside(trial) &&
               abs(_mwh_dispersion(plasma, trial, rule).value) < abs(data.value)
                omega = trial
                accepted = true
                break
            end
        end
        accepted || error("whistler continuation stalled or left the branch box")
    end
    error("whistler reference iteration limit reached")
end

function _mwh_reference(ion_mass, rules)
    cold = _mwh_cold(ion_mass)
    paths = map(rules) do rule
        seed = complex(cold, -1e-5)
        rows = NamedTuple[]
        for j = 0:_MWH_THERMAL_STEPS
            # Keep finite-mass ions populated throughout, and continue only
            # the electron thermal width from half to its full value.
            sigma = _MWH_SIGMA * (1 + j / _MWH_THERMAL_STEPS) / 2
            plasma = _mwh_plasma(ion_mass, sigma)
            pole = _mwh_root(plasma, seed, rule)
            abs(pole.omega - seed) <= 0.12 &&
                imag(pole.omega) < 0 &&
                pole.residual <= _MWH_REFERENCE_RESIDUAL ||
                error("whistler reference fails branch or residual admission")
            tail = sum(s -> _mwh_tail(s, pole.omega, rule), plasma)
            tail <= 1e-12 || error("whistler Gaussian tail exceeds its fixed reference bound")
            push!(rows, (; sigma, pole..., tail))
            seed = pole.omega
        end
        return rows
    end
    differences = map((a, b) -> abs(a.omega - b.omega), paths...)
    maximum(differences) <= _MWH_REFERENCE_SHIFT ||
        error("independent whistler quadrature rules disagree along continuation")
    plasma = _mwh_plasma(ion_mass)
    omega = last(last(paths)).omega
    e_over_b = -im * omega / _MWH_K
    j_over_b = (omega^2 - (_MWH_K * _MWH_C)^2) / _MWH_K
    drift_over_b = map(plasma) do s
        return (s.q / s.m) * _mwh_response(s, omega, last(rules)).G * e_over_b
    end
    polarization_residual =
        abs(sum(s.n * s.q * u for (s, u) in zip(plasma, drift_over_b)) - j_over_b)
    polarization_residual <= _MWH_REFERENCE_RESIDUAL ||
        error("whistler species current fails the Maxwell polarization identity")
    return (;
        omega,
        cold,
        paths,
        differences,
        plasma,
        e_over_b,
        j_over_b,
        drift_over_b,
        polarization_residual,
    )
end
