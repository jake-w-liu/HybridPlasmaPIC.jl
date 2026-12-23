# Peak CPML stretch shared by the time-domain layer and its reflection oracle.
const CPML_PEAKS = (2.0, 0.4)
const CLASSICAL_PEAKS = (1.0, 0.0)

struct LayerCase
    name::String
    method::Symbol
    geometry::Symbol
    polarization::Symbol
    resolution::Int
    wavelength::Float64
    transverse_mode::Int
    depth::Float64
    peak_rate::Float64
    profile::Symbol
    taper_flat::Float64
    padding::Int
end

function LayerCase(
    name,
    method;
    geometry = :normal,
    polarization = :te,
    resolution = 16,
    wavelength = 1.0,
    transverse_mode = 0,
    depth = 2.0,
    peak_rate = 4.0,
    profile = :quadratic,
    taper_flat = geometry === :corner ? 2.6 : 3.5,
    padding = 0,
)
    return LayerCase(
        name,
        method,
        geometry,
        polarization,
        resolution,
        wavelength,
        transverse_mode,
        depth,
        peak_rate,
        profile,
        taper_flat,
        padding,
    )
end

function discrete_wave(kx, ky, dx, dt, polarization)
    k = (kx, ky)
    difference = map(value -> 2 * sin(value * dx / 2) / dx, k)
    magnitude = hypot(difference...)
    angle = asin(dt * magnitude / 2)
    cosine = cos(angle)
    direction = map(value -> value / magnitude, difference)
    x, y = direction
    # The stored fields are synchronous at the ends of magnetic-electric-
    # magnetic KDK. B is the spatial cross product times cos(omega*dt/2).
    E, B = if polarization === :te
        (0.0, 0.0, 1.0), (cosine * y, -cosine * x, 0.0)
    else
        (-y, x, 0.0), (0.0, 0.0, cosine)
    end
    group = map(k, direction) do value, projected
        projected * cos(value * dx / 2) / cosine
    end
    return (; k, omega = 2 * angle / dt, group, E, B)
end

function packet_modes(case, dx, dt, transverse_period)
    k0 = 2π / case.wavelength
    corner = case.geometry === :corner
    ky = corner ? k0 / sqrt(2.0) : 2π * case.transverse_mode / transverse_period
    abs(ky) < k0 || throw(ArgumentError("selected transverse mode is evanescent at the carrier"))
    kx = sqrt(k0^2 - ky^2)
    carrier = discrete_wave(kx, ky, dx, dt, case.polarization)
    # Finite Gaussian quadrature in k space. Only propagating, positive-x
    # components are admitted. The corner also requires positive-y group.
    offsets = range(-2.5, 2.5; length = 13)
    transverse_offsets = corner ? offsets : (0.0,)
    bandwidth = corner ? 0.65 : 0.72
    modes = map(Iterators.product(offsets, transverse_offsets)) do (a, b)
        k = (kx + a * bandwidth, ky + b * bandwidth)
        0 < k[1] < π / dx && abs(k[2]) < π / dx && (!corner || k[2] > 0) ||
            throw(ArgumentError("packet spectrum reaches a grazing or aliased mode"))
        wave = discrete_wave(k..., dx, dt, case.polarization)
        return (; wave..., weight = exp(-(a^2 + b^2) / 2))
    end
    weight_sum = sum(mode -> mode.weight, modes)
    return carrier, map(mode -> (; mode..., weight = mode.weight / weight_sum), modes)
end

function sample_window(first, last, dt)
    start, stop = ceil(Int, max(0.0, first) / dt), floor(Int, last / dt)
    stop > start || throw(ArgumentError("measurement window has fewer than two samples"))
    return (first = start, last = stop)
end

function reference_cells(test_count, step_count, support_end, observation_end, dx)
    # Each of the three curl stages has half-cell spatial reach. Two cells per
    # complete step is a conservative signal bound in each coordinate.
    outward_and_return =
        2 * step_count + ceil(Int, support_end / dx) + ceil(Int, observation_end / dx)
    return max(test_count, cld(outward_and_return, 2) + 4)
end

function case_plan(case)
    ispow2(case.resolution) && case.resolution >= 8 ||
        throw(ArgumentError("resolution must be a power of two of at least eight"))
    case.polarization in (:te, :tm) || throw(ArgumentError("unknown polarization"))
    case.geometry in (:normal, :slab, :corner) || throw(ArgumentError("unknown geometry"))
    case.geometry !== :normal ||
        iszero(case.transverse_mode) ||
        throw(ArgumentError("normal incidence requires zero transverse mode"))
    case.geometry !== :corner ||
        iszero(case.transverse_mode) ||
        throw(ArgumentError("the localized corner packet selects its own transverse spectrum"))
    case.method in (:conductive, :pml, :cpml) || throw(ArgumentError("unknown layer"))
    dx = inv(Float64(case.resolution))
    dt = dx / 2
    length_x = case.geometry === :corner ? 16.0 : 32.0
    length_y = case.geometry === :corner ? length_x : 4.0
    boundaries =
        case.geometry === :normal ? (:pec,) :
        case.geometry === :slab ? (:pec, :periodic) : (:pec, :pec)
    lengths = length(boundaries) == 1 ? (length_x,) : (length_x, length_y)
    n = map(length -> Int(length / dx), lengths)
    depth_in_cells = case.depth / dx
    isfinite(depth_in_cells) && isinteger(depth_in_cells) && 1 <= depth_in_cells < first(n) ||
        throw(ArgumentError("layer width must be a whole number of cells inside the test domain"))
    depth = Int(depth_in_cells)
    corner = case.geometry === :corner
    center = corner ? (5.0, 5.0) : (8.0, 0.0)
    taper = (case.taper_flat, corner ? 3.5 : 4.5)
    0 < taper[1] < taper[2] || throw(ArgumentError("taper radii are not ordered"))
    case.padding >= 0 || throw(ArgumentError("reference padding must be nonnegative"))
    support_low = center[1] - taper[2]
    support_high = center[1] + taper[2]
    interface = length_x - case.depth
    roi = (5.5, 9.0)
    # The two scalar probes occupy different x staggerings. Use a dyadic
    # coordinate on the selected lattice and record that actual position.
    plane = 16.0 + (case.polarization === :tm ? dx / 2 : 0.0)
    observation_end = corner ? roi[2] : plane
    0 < support_low < support_high < interface && observation_end < interface ||
        throw(ArgumentError("seed support or measurement region meets the material layer"))
    carrier, modes = packet_modes(case, dx, dt, length_y)
    vxlo, vxhi = extrema(mode -> mode.group[1], modes)
    if corner
        vylo, vyhi = extrema(mode -> mode.group[2], modes)
        vxlo, vxhi = min(vxlo, vylo), max(vxhi, vyhi)
    end
    vxlo > 0 || throw(ArgumentError("packet contains a nonpositive incident group velocity"))
    guard = 2π / carrier.omega + 2 * dt
    incident =
        corner ? nothing :
        sample_window(
            (plane - support_high) / vxhi - guard,
            (plane - support_low) / vxlo + guard,
            dt,
        )
    reflection = sample_window(
        (2 * interface - support_high - observation_end) / vxhi - guard,
        (2 * length_x - support_low - (corner ? roi[1] : plane)) / vxlo + guard,
        dt,
    )
    incident === nothing ||
        incident.last < reflection.first ||
        throw(ArgumentError("incident and reflected window estimates overlap"))
    # The fastest echo comes back to the probe from the lower wall at this time.
    second_echo = (2 * interface - support_high + observation_end) / vxhi - guard
    single_echo = reflection.last * dt < second_echo
    early = (first = 0, last = reflection.first - 1)
    late = (
        first = reflection.last + 1,
        last = reflection.last + ceil(Int, 8 * (2π / carrier.omega) / dt),
    )
    # Sample the corner more sparsely since its observable is a spatial norm.
    sample_stride = corner ? 4 : 1
    last_step = cld(late.last, sample_stride) * sample_stride
    reference_n = ntuple(length(n)) do d
        boundaries[d] === :periodic && return n[d]
        cells = reference_cells(n[d], last_step, support_high, observation_end, dx)
        return cells + case.padding
    end
    return (;
        dx,
        dt,
        n,
        reference_n,
        boundaries,
        depth,
        center,
        taper,
        carrier,
        modes,
        plane,
        roi,
        interface,
        incident,
        reflection,
        early,
        late,
        last_step,
        sample_stride,
        single_echo,
        source_group_bounds = (vxlo, vxhi),
    )
end

function taper_value(distance, taper)
    flat, outer = taper
    distance >= outer && return 0.0
    distance <= flat && return 1.0
    return cospi((distance - flat) / (2 * (outer - flat)))^2
end

function seed_packet!(vacuum, case, plan)
    g = vacuum.g
    for (family, arrays, field) in
        ((:electric, vacuum.fields.E, :E), (:magnetic, vacuum.fields.B, :B)),
        component = 1:3

        array = arrays[component]
        all(mode -> iszero(getproperty(mode, field)[component]), plan.modes) && continue
        coordinates = yee_coordinates(g, family, component)
        for index in CartesianIndices(array)
            x = coordinates[1][index[1]] - plan.center[1]
            window = taper_value(abs(x), plan.taper)
            iszero(window) && continue
            y = length(coordinates) == 1 ? 0.0 : coordinates[2][index[2]] - plan.center[2]
            if case.geometry === :corner
                window *= taper_value(abs(y), plan.taper)
                iszero(window) && continue
            end
            value = sum(plan.modes) do mode
                amplitude = getproperty(mode, field)[component]
                return mode.weight * amplitude * cos(mode.k[1] * x + mode.k[2] * y)
            end
            array[index] = window * value
        end
    end
    apply_yee_pec!(vacuum.fields, g)
    return vacuum
end
