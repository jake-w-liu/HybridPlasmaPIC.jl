# Continuum nonrelativistic Vlasov-Maxwell reference for stationary
# bi-Maxwellian electrons. No simulator or fitted measurements enter here.
const _PWEIBEL_THEORY =
    (k = 1.0, c = 1.0, plasma_frequency = 1.0, longitudinal_sigma = 1 / 8, transverse_sigma = 1 / 4)
const _PWEIBEL_RULES = ((12.0, 3072), (16.0, 8192))

# For omega = i*gamma, zeta = i*gamma/(sqrt(2)*k*sigma_x), and
# -zeta*Z(zeta) = beta*int_0^inf exp(-u^2/2-beta*u) du with beta = sqrt(2)*Im(zeta).
# Composite Simpson integration avoids exponentiating beta^2/2 separately.
function _pweibel_orbit(beta, cutoff, steps)
    h = cutoff / steps
    integral = 1.0 + exp(-cutoff^2 / 2 - beta * cutoff)
    for j = 1:(steps-1)
        u = h * j
        integral += (isodd(j) ? 4 : 2) * exp(-u^2 / 2 - beta * u)
    end
    return h * integral / 3
end

function _pweibel_dispersion(parameters, gamma, rule)
    ratio = (parameters.transverse_sigma / parameters.longitudinal_sigma)^2
    plasma2 = parameters.plasma_frequency^2
    beta = gamma / (parameters.k * parameters.longitudinal_sigma)
    vacuum = gamma^2 + (parameters.k * parameters.c)^2
    anisotropy = plasma2 * (ratio - 1)
    response = plasma2 * ratio * beta * _pweibel_orbit(beta, rule...)
    return vacuum - anisotropy + response
end

function _pweibel_positive_root(parameters, rule)
    response = gamma -> _pweibel_dispersion(parameters, gamma, rule)
    low = 0.0
    response(low) < 0 || return nothing
    ratio = (parameters.transverse_sigma / parameters.longitudinal_sigma)^2
    high = parameters.plasma_frequency * sqrt(ratio - 1)
    response(high) > 0 || error("Weibel reference root is not bracketed")
    # beta*G(beta) = int_0^inf exp(-w-w^2/(2beta^2)) dw increases
    # monotonically for beta>0, so this bracket contains one growing pole.
    while high - low > 8eps(high)
        middle = (low + high) / 2
        if response(middle) < 0
            low = middle
        else
            high = middle
        end
    end
    gamma = (low + high) / 2
    cutoff = first(rule)
    beta = gamma / (parameters.k * parameters.longitudinal_sigma)
    tail =
        parameters.plasma_frequency^2 * ratio * beta * exp(-cutoff^2 / 2 - beta * cutoff) /
        (cutoff + beta)
    return (; gamma, residual = abs(response(gamma)), tail)
end

function _pweibel_reference()
    parameters = _PWEIBEL_THEORY
    low, high = map(rule -> _pweibel_positive_root(parameters, rule), _PWEIBEL_RULES)
    low !== nothing && high !== nothing || error("no growing anisotropic Weibel root")
    quadrature_difference = abs(low.gamma - high.gamma)
    min(low.gamma, high.gamma) > 0 &&
        quadrature_difference <= 1e-9 &&
        max(low.residual, high.residual) <= 1e-12 &&
        max(low.tail, high.tail) <= 1e-20 ||
        error("independent Weibel root fails its quadrature or residual gate")
    isotropic = merge(parameters, (transverse_sigma = parameters.longitudinal_sigma,))
    _pweibel_positive_root(isotropic, last(_PWEIBEL_RULES)) === nothing ||
        error("isotropic reference admits a growing Weibel root")
    gamma, k, c = high.gamma, parameters.k, parameters.c
    return (;
        parameters,
        low,
        high,
        quadrature_difference,
        omega = im * gamma,
        electric_over_magnetic = im * gamma / k,
        current_over_magnetic = -im * (k * c^2 + gamma^2 / k),
    )
end
