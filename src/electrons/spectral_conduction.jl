# Heat conduction with Fourier derivatives for a stored scalar electron pressure. The
# temperature is the quotient of pressure and density. Each formula of a cell is rounded once,
# and the heat of all cells adds up to exactly zero. The distributed hybrid model evaluates the
# same formulas on its own transforms.
const _HeatFluxQ = Rational{BigInt}

# Scratch arrays of one evaluation. `odd` and `nyquist` hold the derivatives of the temperature
# and then the heat flux. The divergence along each axis replaces `odd` at the end. `rate` holds
# the pressure rate of each cell before it is rounded.
struct _SpectralConductionWorkspace{D,T}
    odd::NTuple{D,Array{T,D}}
    nyquist::NTuple{D,Array{T,D}}
    rate::Array{_BoundedDouble,D}
end

const _SpectralConductionClosure =
    Union{ConductingElectrons,FieldAlignedConductingElectrons,_FluxLimitedTransportClosure}

_conduction_storage(::FourierGrid, ::ElectronClosure) = nothing
function _conduction_storage(g::FourierGrid{D,T}, ::_SpectralConductionClosure) where {D,T}
    channels() = ntuple(_ -> zeros(T, g.n), Val(D))
    return _SpectralConductionWorkspace{D,T}(channels(), channels(), zeros(_BoundedDouble, g.n))
end

_conduction_arrays(::Nothing) = ()
_conduction_arrays(w::_SpectralConductionWorkspace) = (w.odd..., w.nyquist..., w.rate)

# Magnetic direction and pressure that the closures admit.
_validate_field_aligned_direction(::ElectronClosure, B, ::Type) = nothing
function _validate_field_aligned_direction(
    closure::FieldAlignedConductingElectrons,
    B,
    ::Type{T},
) where {T}
    parallel, perpendicular = _field_aligned_conductivities(closure, T)
    return parallel == perpendicular ? nothing : _validate_magnetic_direction(B)
end
_validate_field_aligned_direction(c::_FieldAlignedFluxLimitedClosure, B, ::Type) =
    c.κ_parallel == c.κ_perpendicular ? nothing : _validate_magnetic_direction(B)

function _validate_magnetic_direction(B)
    for I in eachindex(B[1], B[2], B[3])
        all(c -> isfinite(B[c][I]), 1:3) ||
            throw(ArgumentError("field-aligned conduction requires finite magnetic direction"))
        all(c -> _particle_stored_zero(B[c][I]), 1:3) &&
            throw(ArgumentError("unequal conductivities require nonzero magnetic direction"))
    end
    return nothing
end

_flux_limited_active(c::FluxLimitedConductingElectrons) = !_particle_stored_zero(c.κ)
_flux_limited_active(c::_FieldAlignedFluxLimitedClosure) =
    !_particle_stored_zero(c.κ_parallel) || !_particle_stored_zero(c.κ_perpendicular)

_validate_flux_pressure(pe, ::ElectronClosure) = nothing
function _validate_flux_pressure(pe, closure::_FluxLimitedTransportClosure)
    _flux_limited_active(closure) || return nothing
    any(_particle_stored_zero, pe) &&
        !all(_particle_stored_zero, pe) &&
        throw(
            ArgumentError(
                "active flux-limited conduction requires positive pressure or a wholly cold state",
            ),
        )
    return nothing
end

_validate_conduction_exchange_mass(::ElectronClosure, mass) = nothing
function _validate_conduction_exchange_mass(closure::_FluxLimitedTransportClosure, mass)
    _exact_rational(closure.electron_mass) == _exact_rational(mass) || throw(
        ArgumentError("flux limiting and electron-ion exchange require the same electron mass"),
    )
    return nothing
end

# The Spitzer law multiplies the conductivities by the power 5/2 of the temperature relative to
# a reference temperature.
_spitzer_reference(::ElectronClosure) = nothing
_spitzer_reference(c::FluxLimitedConductingElectrons) =
    c.conductivity === :spitzer ? c.reference_temperature : nothing
_spitzer_reference(c::FieldAlignedSpitzerConductingElectrons) = c.reference_temperature

# The conductivity across the magnetic field and what it is larger by along the field.
_split_conductivity(c::FluxLimitedConductingElectrons, ::Type) =
    (_exact_rational(c.κ), zero(_HeatFluxQ))
_split_conductivity(c::_FieldAlignedFluxLimitedClosure, ::Type) =
    _split_conductivity(c.κ_parallel, c.κ_perpendicular)
_split_conductivity(c::FieldAlignedConductingElectrons, ::Type{T}) where {T} =
    _split_conductivity(_field_aligned_conductivities(c, T)...)
function _split_conductivity(parallel::Real, perpendicular::Real)
    across = _exact_rational(perpendicular)
    return across, _exact_rational(parallel) - across
end

# An upper bound of the conductivity at temperatures up to `hottest`.
function _flux_conductivity_upper(
    c::_FluxLimitedTransportClosure,
    hottest::_HeatFluxQ,
    ::Type{T},
) where {T}
    across, difference = _split_conductivity(c, T)
    largest = max(across, across + difference)
    reference = _spitzer_reference(c)
    reference === nothing && return largest
    (iszero(largest) || iszero(hottest)) && return zero(_HeatFluxQ)
    growth = (hottest / _exact_rational(reference))^5
    return _scaled_positive_rational_root(T, largest^2 * growth, RoundUp)
end

# The lowest and the highest temperature.
function _temperature_extrema(pressure, density)
    low = high = firstindex(pressure)
    for I in eachindex(pressure, density)
        p, n = pressure[I], density[I]
        isfinite(p) && p >= zero(p) && isfinite(n) && n > zero(n) || throw(
            ArgumentError(
                "electron temperature requires finite nonnegative pressure and positive density",
            ),
        )
        _quotient_less(p, n, pressure[low], density[low]) && (low = I)
        _quotient_less(pressure[high], density[high], p, n) && (high = I)
    end
    quotient(I) = _exact_rational(pressure[I]) / _exact_rational(density[I])
    return quotient(low), quotient(high)
end

_binary_unit(power::Int) = _exact_binary_scale(one(_HeatFluxQ), power)
_binary_power(value::_HeatFluxQ) =
    ndigits(numerator(value); base = 2) - ndigits(denominator(value); base = 2)

# Fill `g.cbuf` with the deviation of the quotient a/b from its first value on each line along
# the axis d, in units of a power of two. A quotient that is constant along the axis gives zeros.
function _load_deviation!(g::FourierGrid{D,T}, a, b, d, power) where {D,T}
    scale = _PreparedRational(_binary_unit(-power))
    for I in CartesianIndices(g.cbuf)
        start = CartesianIndex(ntuple(c -> c == d ? 1 : I[c], Val(D)))
        x, y, x0, y0 = a[I], b[I], a[start], b[start]
        g.cbuf[I] = if x == x0 && y == y0
            zero(T)
        else
            _round_once(T, true) do number
                (number(x) / number(y) - number(x0) / number(y0)) * number(scale)
            end
        end
    end
    return nothing
end

# The symbol of an axis divided by a power of two, together with that power. The derivative
# has the symbol ik. In place of the Nyquist mode, which has no odd derivative, stands i|k|. The
# result for real values then contains their derivative in its real part and the Nyquist mode
# times |k| in its imaginary part.
function _derivative_symbol(g::FourierGrid{D,T}, d) where {D,T}
    waves, half = copy(g.kvec[d]), g.n[d] ÷ 2 + 1
    iseven(g.n[d]) && (waves[half] = abs(g.kfull[d][half]))
    largest = maximum(abs, waves)
    iszero(largest) && return nothing
    power = exponent(largest)
    return (; factors = map(k -> complex(zero(T), ldexp(k, -power)), waves), power)
end

function _second_derivative_symbol(g::FourierGrid, d)
    largest = maximum(abs, g.kfull[d])
    iszero(largest) && return nothing
    power = exponent(largest)
    return (; factors = map(k -> -ldexp(k, -power)^2, g.kfull[d]), power = 2power)
end

# Apply a symbol along the axis d to the values in `g.cbuf`. The result has to be multiplied by
# two to the power that is returned, which is `nothing` if all values are zero. The transforms
# start from numbers of the size one, so they can neither overflow nor lose a digit that counts.
function _apply_symbol!(g::FourierGrid{D,T}, d, symbol) where {D,T}
    values = g.cbuf
    largest = zero(T)
    for value in values
        largest = max(largest, abs(real(value)), abs(imag(value)))
    end
    iszero(largest) && return nothing
    power = exponent(largest)
    for I in eachindex(values)
        values[I] = complex(ldexp(real(values[I]), -power), ldexp(imag(values[I]), -power))
    end
    g.plan * values
    for I in CartesianIndices(values)
        values[I] *= symbol.factors[I[d]]
    end
    g.iplan * values
    return power + symbol.power
end

# Store the derivatives of the quotient a/b with the extrema `low` and `high`. Their largest
# magnitude lies in [1/2, 1) of the unit that is returned, or of `nothing` if all are zero.
function _quotient_gradient!(
    work::_SpectralConductionWorkspace{D,T},
    a,
    b,
    (low, high),
    g::FourierGrid{D,T},
) where {D,T}
    span, top = _binary_power(high - low), typemin(Int)
    powers = fill(top, D)
    for d = 1:D
        odd, nyquist = work.odd[d], work.nyquist[d]
        fill!(odd, zero(T))
        fill!(nyquist, zero(T))
        symbol = _derivative_symbol(g, d)
        symbol === nothing && continue
        _load_deviation!(g, a, b, d, span)
        power = _apply_symbol!(g, d, symbol)
        power === nothing && continue
        largest = zero(T)
        for I in eachindex(odd, nyquist, g.cbuf)
            odd[I] = real(g.cbuf[I])
            # An odd number of nodes has no Nyquist mode.
            iseven(g.n[d]) && (nyquist[I] = imag(g.cbuf[I]))
            largest = max(largest, abs(odd[I]), abs(nyquist[I]))
        end
        iszero(largest) && continue
        powers[d] = power
        top = max(top, power + exponent(largest) + 1)
    end
    top == typemin(Int) && return nothing
    for d = 1:D
        powers[d] == typemin(Int) && continue
        shift = powers[d] - top
        for row in (work.odd[d], work.nyquist[d])
            map!(x -> ldexp(x, shift), row, row)
        end
    end
    return _binary_unit(span + top)
end

# The six components of the classical flux without its sign, three of the odd derivatives and
# three of the Nyquist modes. The conductivities of `law` contain the units of the gradient and
# of the flux.
@inline function _classical_heat_flux(number::N, gradient, direction, law) where {N}
    across = number(law.across)
    law.difference === nothing && return map(slope -> across * number(slope), gradient)
    b, difference = map(number, direction), number(law.difference)
    square = _formula_dot(number, direction, direction)
    odd = (gradient[1], gradient[2], gradient[3])
    along = difference * _formula_dot(number, direction, odd) / square
    return (
        ntuple(d -> across * number(gradient[d]) + b[d] * along, Val(3))...,
        ntuple(Val(3)) do d
            (across + difference * (b[d] * b[d]) / square) * number(gradient[d+3])
        end...,
    )
end

@inline _sum_of_squares(values) = +(map(x -> x * x, values)...)

# The square of the largest possible flux.
@inline _heat_cap_square(number::N, pressure, density, law) where {N} =
    number(law.cap) * number(pressure) * number(pressure) * number(pressure) / number(density)

# The heat flux -q, or -q/(1 + |q|/cap) with a cap. The Spitzer factor and the ratio of the
# sizes are rounded up to the digits of T. The ratio is then enlarged a little more, so that the
# flux stays below its cap when its components are rounded.
@inline function _heat_flux_formula(
    number::N,
    ::Type{T},
    gradient,
    direction,
    pressure,
    density,
    law,
) where {N,T}
    flux = _classical_heat_flux(number, gradient, direction, law)
    law.cap === nothing && return map(-, flux)
    if law.reference !== nothing
        relative = number(pressure) / (number(density) * number(law.reference))
        square = relative * relative
        factor = _formula_root_up(number, T, square * square * relative)
        flux = map(q -> factor * q, flux)
    end
    square = _sum_of_squares(flux) / _heat_cap_square(number, pressure, density, law)
    margin = number(1 + 2 * Float64(eps(T)))
    divisor = number(1.0) + margin * _formula_root_up(number, T, square)
    return map(q -> -(q / divisor), flux)
end

# The flux of one cell with each component rounded once. Components far below the unit of the
# flux become zero.
@inline function _heat_flux(::Type{T}, gradient, direction, p, n, law, nearest::Bool) where {T}
    flux = _round_each_once(T, nearest) do number
        _heat_flux_formula(number, T, gradient, direction, p, n, law)
    end
    return map(q -> abs(q) < floatmin(T) ? zero(T) : q, flux)
end

# The binary logarithm of the largest flux, up to a factor between one half and one. The product
# of the largest conductivity and the unit of the gradient need not fit the range of T.
function _limited_flux_logarithm(closure, gradient, pressure, density, conductivity)
    logarithm(x) = Float64(log2(BigFloat(x)))
    classical = logarithm(conductivity)
    cap = logarithm(closure.α) - logarithm(closure.electron_mass) / 2
    reference = _spitzer_reference(closure)
    offset = reference === nothing ? 0.0 : logarithm(reference)
    largest = -Inf
    for I in eachindex(pressure, density)
        slope = Float64(maximum(row -> abs(row[I]), gradient))
        size = log2(Float64(pressure[I]))
        temperature = size - log2(Float64(density[I]))
        growth = reference === nothing ? 0.0 : 5 * (temperature - offset) / 2
        largest = max(largest, min(classical + log2(slope) + growth, cap + size + temperature / 2))
    end
    return largest
end

function _heat_flux_law(closure, conductivity, gradient_unit, flux_unit)
    across, difference = conductivity
    scale, reference = gradient_unit / flux_unit, _spitzer_reference(closure)
    prepared(x) = _PreparedRational(_exact_rational(x))
    cap = if closure isa _FluxLimitedTransportClosure
        coefficient = _exact_rational(closure.α)^2 / _exact_rational(closure.electron_mass)
        prepared(coefficient / flux_unit^2)
    else
        nothing
    end
    return (;
        across = prepared(across * scale),
        difference = iszero(difference) ? nothing : prepared(difference * scale),
        cap,
        reference = reference === nothing ? nothing : prepared(reference),
    )
end

# The components of the gradient or of the flux in one cell. Axes that the grid does not have
# contribute zero.
@inline function _six_channels(odd::NTuple{D,Array{T,D}}, nyquist, I) where {D,T}
    cell(rows) = ntuple(d -> d <= D ? rows[d][I] : zero(T), Val(3))
    return (cell(odd)..., cell(nyquist)...)
end

# Replace the gradient, given in `unit`, by the heat flux. Return the law of the flux and its
# unit, or `nothing` if there is no flux.
function _replace_by_heat_flux!(
    work::_SpectralConductionWorkspace{D,T},
    closure,
    pressure,
    density,
    B,
    unit,
) where {D,T}
    conductivity = _split_conductivity(closure, T)
    largest = max(conductivity[1], sum(conductivity)) * unit
    power = if closure isa _FluxLimitedTransportClosure
        rows = (work.odd..., work.nyquist...)
        logarithm = _limited_flux_logarithm(closure, rows, pressure, density, largest)
        logarithm == -Inf && return nothing
        ceil(Int, logarithm)
    else
        _binary_power(largest)
    end
    flux_unit = _binary_unit(power)
    law = _heat_flux_law(closure, conductivity, unit, flux_unit)
    _heat_flux_cells!(work, pressure, density, B, law)
    return law, flux_unit
end

function _heat_flux_cells!(
    work::_SpectralConductionWorkspace{D,T},
    pressure,
    density,
    B,
    law,
) where {D,T}
    for I in eachindex(pressure, density)
        gradient = _six_channels(work.odd, work.nyquist, I)
        flux = _heat_flux(T, gradient, _cell_values(B, I), pressure[I], density[I], law, true)
        for d = 1:D
            work.odd[d][I], work.nyquist[d][I] = flux[d], flux[d+3]
        end
    end
    return nothing
end

# Sources of heat in every cell. The heat is the sum of the sources times their factors, less
# the mean of that sum over all cells.
function _conserving_heat(sources, factors)
    total = sum(map((factor, row) -> factor * _exact_float_sum(row), factors, sources))
    return (; sources, factors, mean = total / length(first(sources)))
end

# The heat -Σ D_d q_d + Σ N_d r_d of the fluxes q of the derivatives D and r of the Nyquist
# modes N. Both come from one transform for each axis.
function _heat_of_flux!(
    work::_SpectralConductionWorkspace{D,T},
    unit,
    g::FourierGrid{D,T},
) where {D,T}
    factors = map(work.odd, work.nyquist, ntuple(identity, Val(D))) do odd, nyquist, d
        symbol = _derivative_symbol(g, d)
        power = if symbol === nothing
            nothing
        else
            for I in eachindex(odd, nyquist, g.cbuf)
                g.cbuf[I] = -complex(odd[I], nyquist[I])
            end
            _apply_symbol!(g, d, symbol)
        end
        if power === nothing
            fill!(odd, zero(T))
            zero(_HeatFluxQ)
        else
            map!(real, odd, g.cbuf)
            unit * _binary_unit(power)
        end
    end
    return _conserving_heat(work.odd, factors)
end

# The heat κ ∇²(p/n), with the second derivative along each axis of the deviation along it.
function _isotropic_heat!(
    work::_SpectralConductionWorkspace{D,T},
    κ,
    pressure,
    density,
    (low, high),
    g::FourierGrid{D,T},
) where {D,T}
    span, conductivity = _binary_power(high - low), _exact_rational(κ)
    factors = map(work.odd, ntuple(identity, Val(D))) do source, d
        symbol = _second_derivative_symbol(g, d)
        power = if symbol === nothing
            nothing
        else
            _load_deviation!(g, pressure, density, d, span)
            _apply_symbol!(g, d, symbol)
        end
        if power === nothing
            fill!(source, zero(T))
            zero(_HeatFluxQ)
        else
            map!(real, source, g.cbuf)
            conductivity * _binary_unit(span + power)
        end
    end
    return _conserving_heat(work.odd, factors)
end

# Store the heat by conduction in `work` and describe it as `_conserving_heat` does. The result
# is `nothing` without a conductivity or with the same temperature everywhere.
function _conduction_heat!(
    work::_SpectralConductionWorkspace{D,T},
    closure,
    pressure,
    density,
    B,
    g::FourierGrid{D,T},
) where {D,T}
    iszero(_electron_conductivity(closure, T)) && return nothing
    _boris_accuracy_mode() || throw(
        ArgumentError("active electron conduction requires nearest rounding and gradual underflow"),
    )
    SpectralOperators._laplacian_gain(g.kfull)
    _validate_field_aligned_direction(closure, B, T)
    extrema = _temperature_extrema(pressure, density)
    first(extrema) == last(extrema) && return nothing
    return _nonuniform_heat!(work, closure, pressure, density, B, extrema, g)
end

_nonuniform_heat!(work, closure::ConductingElectrons, pressure, density, B, extrema, g) =
    _isotropic_heat!(work, eltype(pressure)(closure.κ), pressure, density, extrema, g)

function _nonuniform_heat!(
    work,
    closure::FieldAlignedConductingElectrons,
    pressure,
    density,
    B,
    extrema,
    g,
)
    parallel, perpendicular = _field_aligned_conductivities(closure, eltype(pressure))
    parallel == perpendicular &&
        return _isotropic_heat!(work, perpendicular, pressure, density, extrema, g)
    return _tensor_heat!(work, closure, pressure, density, B, extrema, g)
end

function _nonuniform_heat!(
    work,
    closure::_FluxLimitedTransportClosure,
    pressure,
    density,
    B,
    extrema,
    g,
)
    low, high = extrema
    low > 0 ||
        throw(ArgumentError("active nonuniform electron conduction requires positive temperature"))
    heat = _tensor_heat!(work, closure, pressure, density, B, extrema, g)
    heat === nothing && return nothing
    _heat_entropy(heat, pressure, density, (low + high) / 2) >= 0 ||
        throw(ArgumentError("projected electron conductive source decreases entropy"))
    return heat
end

function _tensor_heat!(work, closure, pressure, density, B, extrema, g)
    unit = _quotient_gradient!(work, pressure, density, extrema, g)
    unit === nothing && return nothing
    flux = _replace_by_heat_flux!(work, closure, pressure, density, B, unit)
    return flux === nothing ? nothing : _heat_of_flux!(work, last(flux), g)
end

# The entropy source Σ h/T of the heat h, whose sum over all cells is zero. The inverse
# temperature may therefore be measured from that of the `middle` temperature. Each term is then
# of second order in the contrast of the temperature, and the terms do not cancel.
function _heat_entropy(heat, pressure, density, middle)
    factors = map(_PreparedRational, heat.factors)
    mean, reference = map(_PreparedRational, (heat.mean, inv(middle)))
    nearest, total = _boris_accuracy_mode(), _ExactProductSum()
    for I in eachindex(pressure, density)
        values, p, n = _cell_values(heat.sources, I), pressure[I], density[I]
        function term(number)
            source = _formula_dot(number, factors, values) - number(mean)
            return source * (number(n) / number(p) - number(reference))
        end
        _add_short!(total, term, nearest)
    end
    return _exact_rational(total)
end

# Sums over all cells that show how well the heat of a stage obeys its laws: the heat itself, its
# products with the temperature and the inverse temperature, the dissipation that both should
# give, and the largest squared part of the cap. Terms with a divisor enter with about 100 bits.
function _conduction_budget(
    closure::_SpectralConductionClosure,
    pressure::Array{T,D},
    density,
    B,
    g::FourierGrid{D,T},
) where {T,D}
    work, zeroQ = _conduction_storage(g, closure), zero(_HeatFluxQ)
    heat = _conduction_heat!(work, closure, pressure, density, B, g)
    limited = closure isa _FluxLimitedTransportClosure
    if heat === nothing
        still = (total = zeroQ, variance = zeroQ, dissipation = zeroQ)
        limited || return still
        return merge(
            still,
            (
                entropy = zeroQ,
                entropy_target = zeroQ,
                entropy_adjoint_target = zeroQ,
                max_constitutive_cap_fraction_squared = zeroQ,
                max_prepared_cap_fraction_squared = zeroQ,
            ),
        )
    end
    sums = map(_exact_float_sum, heat.sources)
    total = sum(map(*, heat.factors, sums)) - length(pressure) * heat.mean
    variance = _cell_sum(eachindex(pressure, density)) do number, I
        factors, values = heat.factors, _cell_values(heat.sources, I)
        source = _formula_dot(number, factors, values) - number(heat.mean)
        source * (number(pressure[I]) / number(density[I]))
    end
    extrema = _temperature_extrema(pressure, density)
    entropy = limited ? _heat_entropy(heat, pressure, density, sum(extrema) / 2) : zeroQ
    # The same steps again, which now keep the gradient and the flux.
    rows(work) = (work.odd..., work.nyquist...)
    products(a, b) = sum(map(_exact_array_dot, a, b))
    unit = _quotient_gradient!(work, pressure, density, extrema, g)
    unit === nothing && (unit = zeroQ)
    odd, nyquist = map(copy, work.odd), map(copy, work.nyquist)
    slopes = (odd..., nyquist...)
    across, difference = if closure isa ConductingElectrons
        _exact_rational(T(closure.κ)), zeroQ
    else
        _split_conductivity(closure, T)
    end
    if !limited && iszero(difference)
        return (; total, variance, dissipation = across * unit^2 * products(slopes, slopes))
    end
    law, flux_unit = _replace_by_heat_flux!(work, closure, pressure, density, B, unit)
    dissipation = -unit * flux_unit * products(slopes, rows(work))
    limited || return (; total, variance, dissipation)
    target = _cell_sum(eachindex(pressure, density)) do number, I
        coldness = number(density[I]) / number(pressure[I])
        flow, slope = _cell_values(rows(work), I), _cell_values(slopes, I)
        -(_formula_dot(number, flow, slope) * (coldness * coldness))
    end
    constitutive = prepared = zeroQ
    exact = _ExactNumber()
    for I in eachindex(pressure, density)
        gradient = _six_channels(odd, nyquist, I)
        cell = (gradient, _cell_values(B, I), pressure[I], density[I], law)
        cap = _heat_cap_square(exact, pressure[I], density[I], law)
        constitutive =
            max(constitutive, _sum_of_squares(_heat_flux_formula(exact, T, cell...)) / cap)
        stored = map(exact, _heat_flux(T, cell..., true))
        prepared = max(prepared, _sum_of_squares(stored) / cap)
    end
    inverse = _conduction_storage(g, closure)
    inverse_unit = _quotient_gradient!(inverse, density, pressure, map(inv, reverse(extrema)), g)
    adjoint =
        inverse_unit === nothing ? zeroQ :
        inverse_unit * flux_unit * products(rows(inverse), rows(work))
    return (;
        total,
        variance,
        dissipation,
        entropy,
        entropy_target = unit * flux_unit * target,
        entropy_adjoint_target = adjoint,
        max_constitutive_cap_fraction_squared = constitutive,
        max_prepared_cap_fraction_squared = prepared,
    )
end

# The sum over all cells of a formula that takes the maker of numbers and the cell.
function _cell_sum(formula::F, cells) where {F}
    nearest, total = _boris_accuracy_mode(), _ExactProductSum()
    for I in cells
        _add_short!(total, number -> formula(number, I), nearest)
    end
    return _exact_rational(total)
end
