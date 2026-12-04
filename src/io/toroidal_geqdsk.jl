# The canonical ASCII G-EQDSK header ends in three I4 fields. Modern
# writers also use free-format integers after the descriptive prefix.
function _geqdsk_dimensions(header)
    width = ncodeunits(header)
    if isascii(header) && width >= 60 && (width == 60 || isempty(strip(SubString(header, 61))))
        nr = tryparse(Int, strip(SubString(header, 53, 56)))
        nz = tryparse(Int, strip(SubString(header, 57, 60)))
        if nr !== nothing && nz !== nothing
            return nr::Int, nz::Int
        end
    end
    fields = split(header)
    length(fields) >= 2 || throw(ArgumentError("G-EQDSK header needs R and Z sample counts"))
    nr, nz = tryparse(Int, fields[end-1]), tryparse(Int, fields[end])
    nr === nothing && throw(ArgumentError("G-EQDSK header needs integer R and Z sample counts"))
    nz === nothing && throw(ArgumentError("G-EQDSK header needs integer R and Z sample counts"))
    return nr::Int, nz::Int
end

function _geqdsk_number(token)
    field = strip(token)
    normalized = replace(field, 'D' => 'E', 'd' => 'e')
    value = tryparse(Float64, normalized)
    if value === nothing
        # Fortran may omit the exponent letter when the exponent has three digits.
        compact = match(r"^([+-]?[0-9]+\.[0-9]*)([+-][0-9]{3})$", field)
        compact === nothing && return nothing
        normalized = string(compact[1], 'e', compact[2])
        value = tryparse(Float64, normalized)
    end
    value === nothing && return nothing
    isfinite(value) || return nothing
    if iszero(value)
        mantissa = first(split(normalized, r"[eE]"; limit = 2))
        any(c -> '1' <= c <= '9', mantissa) && return nothing
    end
    return value
end

function _geqdsk_record(line, label)
    fixed = rstrip(line)
    width = ncodeunits(fixed)
    # Prefer fixed width so consecutive records without whitespace can still
    # be distinguished, including adjacent positive values at full width.
    if isascii(fixed) && 16 <= width <= 80 && rem(width, 16) == 0
        values = Float64[]
        for first = 1:16:width
            field = SubString(fixed, first, first + 15)
            isempty(strip(field)) && break
            value = _geqdsk_number(field)
            value === nothing && break
            push!(values, value)
        end
        16 * length(values) == width && return values
    end
    values = Float64[]
    for field in split(line)
        value = _geqdsk_number(field)
        value !== nothing || throw(ArgumentError("invalid G-EQDSK numeric field in $label"))
        push!(values, value)
    end
    return values
end

function _geqdsk_block(io, count, label; retain = true)
    values = Float64[]
    read_count = 0
    while read_count < count
        eof(io) && throw(ArgumentError("incomplete G-EQDSK $label data"))
        record = _geqdsk_record(readline(io), label)
        length(record) <= count - read_count ||
            throw(ArgumentError("extra G-EQDSK numeric fields in $label"))
        retain && append!(values, record)
        read_count += length(record)
    end
    return values
end

function _geqdsk_ordinate(value, label)
    stored = _from_exact(Float64, value)
    isfinite(stored) && (!iszero(stored) || iszero(value)) ||
        throw(ArgumentError("G-EQDSK $label does not fit the output representation"))
    return stored
end

function _geqdsk_axis(start, width, count, label)
    axis = [_geqdsk_ordinate(start + width * (i - 1) / (count - 1), label) for i = 1:count]
    direction = width > 0 ? (1:count) : (count:-1:1)
    order = view(axis, direction)
    all(i -> order[i] < order[i+1], 1:(count-1)) ||
        throw(ArgumentError("G-EQDSK $label ordinates must remain strictly monotone"))
    return axis
end

function _geqdsk_extend_profile!(labels, values, outward, increasing)
    beyond = increasing ? outward > last(labels) : outward < last(labels)
    beyond || return nothing
    push!(labels, outward)
    push!(values, last(values))
    return nothing
end

"""
    read_toroidal_geqdsk(path_or_io; flux_units=:per_radian, poloidal_sign=1,
                        toroidal_sign=1, z_origin=0, f_exterior=:strict,
                        electron_pressure_scale=nothing, pressure_exterior=:strict)

Read standard ASCII G-EQDSK magnetic data as `(R, Z, psi, F)` for the
`axisymmetric_equilibrium` keyword of [`ToroidalAnnulusHybridPIC`](@ref).
The table has metres for R and Z, Wb/rad for poloidal flux, and T·m for F.
With `flux_units=:total`, convert total Wb to Wb/rad. The optional signs are
explicit orientation conversions and must be ±1. Subtract `z_origin` from the
file's cylindrical Z, or use `:magnetic_axis` to center on the recorded axis.
`f_exterior=:edge_constant` extends F at its terminal plasma-boundary value
to the corresponding edge of the rectangular flux data. The strict default
retains the original interval. The solver requires coverage at its annular nodes.

Set a finite positive `electron_pressure_scale` to include a `pressure` table.
The scale converts the file's total plasma pressure in Pa into the desired
electron pressure in model units. The original represented samples and scale
are multiplied exactly. `pressure_exterior=:edge_constant` extends only the
plasma-boundary end of this profile with its terminal value.
"""
function read_toroidal_geqdsk(
    io::IO;
    flux_units::Symbol = :per_radian,
    poloidal_sign::Integer = 1,
    toroidal_sign::Integer = 1,
    z_origin::Union{Real,Symbol} = 0,
    f_exterior::Symbol = :strict,
    electron_pressure_scale::Union{Nothing,Real} = nothing,
    pressure_exterior::Symbol = :strict,
)
    flux_units in (:per_radian, :total) ||
        throw(ArgumentError("G-EQDSK flux_units must be :per_radian or :total"))
    poloidal_sign in (-1, 1) && toroidal_sign in (-1, 1) ||
        throw(ArgumentError("G-EQDSK poloidal and toroidal signs must be ±1"))
    f_exterior in (:strict, :edge_constant) ||
        throw(ArgumentError("G-EQDSK f_exterior must be :strict or :edge_constant"))
    pressure_exterior in (:strict, :edge_constant) ||
        throw(ArgumentError("G-EQDSK pressure_exterior must be :strict or :edge_constant"))
    scale = if electron_pressure_scale === nothing
        pressure_exterior === :strict ||
            throw(ArgumentError("G-EQDSK pressure_exterior requires electron_pressure_scale"))
        nothing
    else
        converted =
            _tah_equilibrium_number(electron_pressure_scale, "G-EQDSK electron pressure scale")
        converted > 0 ||
            throw(ArgumentError("G-EQDSK electron pressure scale must be positive"))
        converted
    end
    if z_origin isa Symbol && z_origin !== :magnetic_axis
        throw(ArgumentError("G-EQDSK z_origin must be a finite height or :magnetic_axis"))
    end
    eof(io) && throw(ArgumentError("empty G-EQDSK input"))
    nr, nz = _geqdsk_dimensions(readline(io))
    nr >= 2 && nz >= 2 ||
        throw(ArgumentError("G-EQDSK needs at least two samples per spatial axis"))
    cells = Base.Checked.checked_mul(nr, nz)

    header = _geqdsk_block(io, 20, "geometry")
    radial_width, axial_width, _, radial_left, axial_mid = header[1:5]
    radial_width > 0 && axial_width > 0 && radial_left >= 0 ||
        throw(ArgumentError("G-EQDSK needs positive box widths and a nonnegative minimum radius"))
    _, magnetic_axis_z, axis_flux, boundary_flux = header[6:9]
    origin =
        z_origin isa Real ? _require_finite_real("G-EQDSK vertical origin", z_origin, Float64) :
        magnetic_axis_z
    Q = _exact_rational
    factor = flux_units === :per_radian ? Q(poloidal_sign) : Q(poloidal_sign) / Q(2π)
    start, stop = Q(axis_flux) * factor, Q(boundary_flux) * factor
    start != stop || throw(ArgumentError("G-EQDSK magnetic-axis and boundary flux must differ"))

    F = _geqdsk_block(io, nr, "F")
    toroidal_sign == -1 && map!(-, F, F)
    pressure = _geqdsk_block(io, nr, "plasma pressure"; retain = scale !== nothing)
    _geqdsk_block(io, nr, "FF derivative"; retain = false)
    _geqdsk_block(io, nr, "pressure derivative"; retain = false)
    poloidal = _geqdsk_block(io, cells, "poloidal flux")
    if flux_units !== :per_radian || poloidal_sign != 1
        map!(x -> _geqdsk_ordinate(Q(x) * factor, "poloidal flux"), poloidal, poloidal)
    end
    _geqdsk_block(io, nr, "safety factor"; retain = false)

    R = _geqdsk_axis(Q(radial_left), Q(radial_width), nr, "R")
    Z = _geqdsk_axis(Q(axial_mid) - Q(axial_width) / 2 - Q(origin), Q(axial_width), nz, "Z")
    labels = _geqdsk_axis(start, stop - start, nr, "F flux")
    increasing = stop > start
    outward = if f_exterior === :edge_constant || pressure_exterior === :edge_constant
        increasing ? maximum(poloidal) : minimum(poloidal)
    else
        last(labels)
    end
    f_exterior === :edge_constant && _geqdsk_extend_profile!(labels, F, outward, increasing)
    magnetic = (R = R, Z = Z, psi = reshape(poloidal, nr, nz), F = (psi = labels, values = F))
    scale === nothing && return magnetic
    all(_stored_nonnegative, pressure) ||
        throw(ArgumentError("G-EQDSK plasma pressure samples must be nonnegative"))
    pressure_labels = labels[1:nr]
    values = map(value -> scale * Q(value), pressure)
    pressure_exterior === :edge_constant &&
        _geqdsk_extend_profile!(pressure_labels, values, outward, increasing)
    return merge(magnetic, (pressure = (psi = pressure_labels, values = values),))
end

function read_toroidal_geqdsk(path::AbstractString; kwargs...)
    return open(io -> read_toroidal_geqdsk(io; kwargs...), path, "r")
end
