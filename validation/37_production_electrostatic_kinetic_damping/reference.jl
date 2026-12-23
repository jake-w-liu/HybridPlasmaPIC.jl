# Independent Maxwellian electrostatic continuum reference. This file uses
# LinearAlgebra only and reads neither a production state nor the mode fitter.
#
# Units: epsilon0 = 1, electron density, charge magnitude, mass and one-axis
# thermal speed are one, so omega_pe = lambda_De = 1. Waves follow
# exp(i*k*x - i*omega*t) and gamma = Im(omega).
const _ESKD_BOX_LENGTH = 20pi
# (cutoff in u = k*v*t, panels, Gauss-Legendre order) for the two rules.
const _ESKD_RULES = ((12.0, 12, 12), (16.0, 24, 16))
const _ESKD_STEPS = 16
const _ESKD_LANGMUIR_START = 0.2
const _ESKD_TEMPERATURE_START = 0.01
# Newton stops once its step is below this fraction of |omega|. The roundoff
# floor of the scaled dispersion function lies well below this level.
const _ESKD_NEWTON_STEP = 1e-12
const _ESKD_QUADRATURE_SHIFT = 5e-10
const _ESKD_TAIL_BOUND = 1e-13
const _ESKD_RESIDUAL = 1e-9

_eskd_k(mode::Integer) = 2pi * mode / _ESKD_BOX_LENGTH

function _eskd_species(name::AbstractString, charge::Real, mass::Real, density::Real, speed::Real)
    q, m, n, v = Float64(charge), Float64(mass), Float64(density), Float64(speed)
    all(isfinite, (q, m, n, v)) && !iszero(q) && m > 0 && n > 0 && v > 0 || throw(
        ArgumentError(
            "kinetic species needs finite nonzero charge and positive mass, density and speed",
        ),
    )
    return (;
        name = String(name),
        charge = q,
        mass = m,
        density = n,
        speed = v,
        plasma2 = n * q^2 / m,
    )
end

# Electrons only for :langmuir (immobile neutralizing ions). Mobile Maxwellian
# ions with T_i/T_e = temperature_ratio and mass ion_mass for :ion_acoustic.
function _eskd_plasma(family::Symbol, ion_mass::Real, temperature_ratio::Real)
    electron = _eskd_species("electron", -1, 1, 1, 1)
    family === :langmuir && return [electron]
    family === :ion_acoustic || throw(ArgumentError("unknown kinetic damping family $(family)"))
    ion = _eskd_species("ion", 1, ion_mass, 1, sqrt(temperature_ratio / ion_mass))
    return [electron, ion]
end

# Golub-Welsch Gauss-Legendre nodes on equal panels of [0, cutoff].
function _eskd_rule(cutoff::Real, panels::Integer, order::Integer)
    cutoff > 0 && isfinite(cutoff) && panels > 0 && order >= 2 ||
        throw(ArgumentError("quadrature rule needs a positive cutoff, panels and order >= 2"))
    coupling = [j / sqrt(4j^2 - 1) for j = 1:(order-1)]
    golub = eigen(SymTridiagonal(zeros(order), coupling))
    half = cutoff / (2panels)
    nodes = Float64[]
    weights = Float64[]
    for panel = 1:panels, j in eachindex(golub.values)
        push!(nodes, (2panel - 1 + golub.values[j]) * half)
        push!(weights, 2abs2(golub.vectors[1, j]) * half)
    end
    return (; cutoff = Float64(cutoff), nodes, weights)
end

# chi_s = omega_ps^2/(k*v_s)^2 * (1 + i*omega*G_s), with
# G_s = integral_0^inf exp(i*omega*t - (k*v_s*t)^2/2) dt. Then
# 1 + i*omega*G_s = 1 + zeta*Z(zeta), zeta = omega/(sqrt(2)*k*v_s), and the
# Gaussian keeps the integral valid at damped poles without contour continuation.
# The integral is evaluated in u = k*v_s*t; dG_s/domega uses the same nodes.
function _eskd_response(species, k::Real, omega::Number, rule)
    a = k * species.speed
    a > 0 && isfinite(a) || throw(ArgumentError("kinetic reference requires finite positive k*v"))
    scaled = omega / a
    G = zero(ComplexF64)
    moment = zero(ComplexF64)
    for (u, w) in zip(rule.nodes, rule.weights)
        term = w * exp(im * scaled * u - u^2 / 2)
        G += term
        moment += u * term
    end
    G /= a
    dG = im * moment / a^2
    factor = species.plasma2 / a^2
    return (;
        G,
        dG,
        chi = factor * (1 + im * omega * G),
        dchi = factor * im * (G + omega * dG),
        scale = factor,
    )
end

# D = 1 + sum(chi_s). `scale` = 1 + sum(omega_ps^2/(k*v_s)^2) bounds the terms
# that cancel in D and normalizes its residual.
function _eskd_dispersion(plasma, k::Real, omega::Number, rule)
    D = one(ComplexF64)
    dD = zero(ComplexF64)
    scale = 1.0
    for species in plasma
        response = _eskd_response(species, k, omega, rule)
        D += response.chi
        dD += response.dchi
        scale += response.scale
    end
    return (; D, dD, scale)
end

# Bound of the neglected Gaussian tail of G_s beyond the cutoff, including the
# omega/(k*v_s) factor that multiplies it in 1 + i*omega*G_s.
function _eskd_tail(species, k::Real, omega::Number, rule)
    a = k * species.speed
    beta = max(0.0, -imag(omega)) / a
    u = rule.cutoff
    u > beta + 2 || error("kinetic reference cutoff does not clear the damped Gaussian exponent")
    return exp(-u^2 / 2 + beta * u) * (1 + abs(omega) / a) / (u - beta)
end

function _eskd_root(plasma, k::Real, rule, seed::Number, inside; step = _ESKD_NEWTON_STEP)
    omega = ComplexF64(seed)
    inside(omega) || error("kinetic reference seed lies outside its branch box")
    for _ = 1:40
        data = _eskd_dispersion(plasma, k, omega, rule)
        isfinite(data.D) && isfinite(data.dD) && !iszero(data.dD) ||
            error("kinetic reference dispersion derivative is unresolved")
        correction = data.D / data.dD
        abs(correction) <= step * abs(omega) &&
            return (; omega, residual = abs(data.D) / data.scale)
        accepted = false
        for shrink = 0:8
            trial = omega - correction / (1 << shrink)
            if inside(trial) && abs(_eskd_dispersion(plasma, k, trial, rule).D) < abs(data.D)
                omega = trial
                accepted = true
                break
            end
        end
        accepted || error("kinetic reference Newton step left its branch box or stalled")
    end
    error("kinetic reference iteration limit reached")
end

const _ESKD_PathRow = @NamedTuple{parameter::Float64, omega::ComplexF64, residual::Float64}

function _eskd_track(parameters, setup, seed::Number, rule)
    rows = _ESKD_PathRow[]
    for parameter in parameters
        stage = setup(parameter)
        root = _eskd_root(stage.plasma, stage.k, rule, seed, stage.inside)
        abs(root.omega - seed) < abs(seed) / 4 ||
            error("kinetic reference discontinuity during branch continuation")
        seed = root.omega
        push!(rows, _ESKD_PathRow((parameter, root.omega, root.residual)))
    end
    return rows
end

_eskd_langmuir_box(omega) = 0.8 < real(omega) < 2 && -0.5 < imag(omega) < 0

# The Langmuir root with mobile ions, from the root with a fixed background. The small response of
# cold ions at this frequency is a difference of terms 1e4 times larger, hence the wider step.
function _eskd_langmuir_root(plasma, k::Real, seed::Number)
    slowest = minimum(species -> k * species.speed, plasma)
    cutoff = first(last(_ESKD_RULES))
    rule = _eskd_rule(cutoff, ceil(Int, cutoff * 2 * abs(seed) / slowest / 8), 16)
    return _eskd_root(plasma, k, rule, seed, _eskd_langmuir_box; step = 1e-9).omega
end

# Continue the warm Langmuir pole in k from the weakly damped Bohm-Gross seed.
function _eskd_langmuir_path(k_target::Real, rule)
    start = _ESKD_LANGMUIR_START
    isfinite(k_target) && k_target >= start ||
        throw(ArgumentError("Langmuir continuation requires k >= $(start)"))
    parameters = [
        j == _ESKD_STEPS ? Float64(k_target) : start + (k_target - start) * j / _ESKD_STEPS for
        j = 0:_ESKD_STEPS
    ]
    plasma = _eskd_plasma(:langmuir, 0, 0)
    setup = k -> (; plasma, k, inside = _eskd_langmuir_box)
    return _eskd_track(parameters, setup, complex(sqrt(1 + 3 * start^2), -1e-4), rule)
end

# Continue the ion-acoustic pole geometrically in Ti/Te from nearly cold ions.
function _eskd_acoustic_path(k::Real, ion_mass::Real, temperature_target::Real, rule)
    start = _ESKD_TEMPERATURE_START
    isfinite(temperature_target) && temperature_target >= start ||
        throw(ArgumentError("ion-acoustic continuation requires Ti/Te >= $(start)"))
    parameters = [
        j == _ESKD_STEPS ? Float64(temperature_target) :
        start * (temperature_target / start)^(j / _ESKD_STEPS) for j = 0:_ESKD_STEPS
    ]
    sound(tau) = sqrt((1 + 3tau) / ion_mass)
    function setup(tau)
        limit = 3k * sound(tau)
        inside = omega -> 0 < real(omega) < limit && -real(omega) < imag(omega) < 0
        return (; plasma = _eskd_plasma(:ion_acoustic, ion_mass, tau), k, inside)
    end
    seed = complex(k * sound(start) / sqrt(1 + k^2), -1e-3)
    return _eskd_track(parameters, setup, seed, rule)
end

# A charge perturbation sum_s q_s*(a0_s + a1_s*v/v_s)*f_s*exp(i*k*x) of the Maxwellians f_s puts
# the numerator sum_s q_s*(a0_s*I0_s + a1_s*I1_s) into the residue of every root omega, with
# I0 = integral f/(omega - k*v) dv = -i*G and I1 the same integral with the weight v/v_s.
function _eskd_numerator_row(plasma, k::Real, omega::Number)
    # Panels short enough for the phase omega*t of the slowest species.
    slowest = minimum(species -> k * species.speed, plasma)
    cutoff = first(last(_ESKD_RULES))
    rule = _eskd_rule(cutoff, max(24, ceil(Int, cutoff * abs(omega) / slowest / 8)), 16)
    return map(plasma) do species
        G = _eskd_response(species, k, omega, rule).G
        return -species.charge * im * G,
        -species.charge * (1 + im * omega * G) / (k * species.speed)
    end
end

# Density and drift amplitudes that excite the pole `omega` but none of the roots `others`. The
# reference species has the density amplitude 1. With no freedom left, the drift of every species
# and the density of the other species follow from the linear system.
function _eskd_projected_load(plasma, k::Real, others, reference_species::Integer)
    rows = map(root -> _eskd_numerator_row(plasma, k, root), others)
    given = (reference_species, 1)
    unknowns = [(s, part) for s in eachindex(plasma) for part = 1:2 if (s, part) != given]
    length(unknowns) == length(others) ||
        error("kinetic reference load needs one root for every free amplitude")
    A = [row[s][part] for row in rows, (s, part) in unknowns]
    b = [-row[reference_species][1] for row in rows]
    solution = A \ b
    amplitudes = ones(ComplexF64, length(plasma), 2)
    foreach((index, value) -> amplitudes[index...] = value, unknowns, solution)
    defect = maximum(rows) do row
        terms = [amplitudes[s, part] * row[s][part] for s in eachindex(plasma) for part = 1:2]
        return abs(sum(terms)) / sum(abs, terms)
    end
    return amplitudes, defect
end

# The pole `omega` and the load that starts it alone among the weakly damped roots. The load is no
# particle eigenfunction: heavily damped roots and the ballistic response decay before the window.
function _eskd_pole(plasma, k::Real, omega::ComplexF64, others, rules, reference_species::Integer)
    high = last(rules)
    responses = [_eskd_response(species, k, omega, high) for species in plasma]
    D = 1 + sum(response -> response.chi, responses)
    scale = 1 + sum(response -> response.scale, responses)
    residual = abs(D) / scale
    residual <= _ESKD_RESIDUAL || error("kinetic reference pole residual is unresolved")
    tail = maximum(_eskd_tail(species, k, omega, rule) for species in plasma for rule in rules)
    tail <= _ESKD_TAIL_BOUND || error("kinetic reference Gaussian tail bound is too large")
    amplitudes, projection = _eskd_projected_load(plasma, k, others, reference_species)
    projection <= _ESKD_RESIDUAL || error("kinetic reference load excites another root")
    moments = map(enumerate(zip(plasma, responses))) do (s, (species, response))
        dn, drift = amplitudes[s, 1], amplitudes[s, 2]
        xi = im * dn / (k * species.density)
        return (; dn, xi, u = drift * species.speed, chi = response.chi)
    end
    # Gauss: i*k*E = sum_s q_s*dn_s.
    E = sum(species.charge * moment.dn for (species, moment) in zip(plasma, moments)) / (im * k)
    all(m -> all(isfinite, (m.dn, m.xi, m.u)), moments) && isfinite(E) && !iszero(E) ||
        error("kinetic reference initialization moments are not finite")
    return (; omega, D, scale, residual, tail, E, moments, projection)
end

"""
    _eskd_reference(family, mode; ion_mass=0, temperature_ratio=0)

Electrostatic Maxwellian pole for `k = 2*pi*mode/(20*pi)`. `:langmuir` uses
kinetic electrons with an immobile background; `:ion_acoustic` adds mobile
Maxwellian ions of mass `ion_mass` and `Ti/Te = temperature_ratio`. Both
quadrature rules continue the branch independently; their final roots must agree
to `5e-10*|omega|`. The backward pole is `-conj(omega)` with its own residual.
"""
function _eskd_reference(
    family::Symbol,
    mode::Integer;
    ion_mass::Real = 0.0,
    temperature_ratio::Real = 0.0,
)
    mode > 0 || throw(ArgumentError("kinetic reference mode must be positive"))
    k = _eskd_k(mode)
    M, tau = Float64(ion_mass), Float64(temperature_ratio)
    rules = map(setting -> _eskd_rule(setting...), _ESKD_RULES)
    if family === :langmuir
        iszero(M) && iszero(tau) || throw(
            ArgumentError("Langmuir profiles use an immobile background: ion_mass = Ti/Te = 0"),
        )
        paths = map(rule -> _eskd_langmuir_path(k, rule), rules)
        reference_species = 1
    elseif family === :ion_acoustic
        isfinite(M) && M > 1 ||
            throw(ArgumentError("ion-acoustic profiles need a finite ion mass above one"))
        paths = map(rule -> _eskd_acoustic_path(k, M, tau, rule), rules)
        reference_species = 2
    else
        throw(ArgumentError("unknown kinetic damping family $(family)"))
    end
    low, high = paths
    omega = last(high).omega
    quadrature_shift = abs(omega - last(low).omega) / abs(omega)
    quadrature_shift <= _ESKD_QUADRATURE_SHIFT ||
        error("kinetic reference quadrature refinement did not agree")
    path_shift = maximum(abs(a.omega - b.omega) / abs(b.omega) for (a, b) in zip(low, high))
    imag(omega) < 0 || error("kinetic reference does not resolve physical damping")
    plasma = _eskd_plasma(family, M, tau)
    # D(-conj(omega)) = conj(D(omega)) without drift or magnetic field.
    mirrored = -conj(omega)
    # An ion-acoustic load must also leave both Langmuir waves of the same plasma at rest.
    fast = if family === :langmuir
        ComplexF64[]
    else
        seed = last(_eskd_langmuir_path(k, last(rules))).omega
        root = _eskd_langmuir_root(plasma, k, seed)
        [root, -conj(root)]
    end
    forward = _eskd_pole(plasma, k, omega, [mirrored; fast], rules, reference_species)
    backward = _eskd_pole(plasma, k, mirrored, [omega; fast], rules, reference_species)
    return (;
        family,
        mode = Int(mode),
        k,
        ion_mass = M,
        temperature_ratio = tau,
        plasma,
        reference_species,
        low,
        high,
        quadrature_shift,
        path_shift,
        forward,
        backward,
    )
end
