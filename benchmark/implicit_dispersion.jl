# Frequencies and damping of single small waves in the implicit models.
#
#   julia --startup-file=no --threads=1 --project=. benchmark/implicit_dispersion.jl
#
# Each wave lies oblique to both axes of a plane and to the magnetic field. The script fails if
# a comparison misses its limit. The linear equations are assembled here, not in the package.
#
# hybrid: cold ions with electrons of constant temperature, and with an evolving pressure. The
#   ions stand in the middle of the cells, so the particle shape multiplies a gather, a deposit
#   and a displacement by known factors. An implicit midpoint step then multiplies a wave with
#   the rate λ by (1 + λ*h/2)/(1 - λ*h/2). The state has to agree with this in every component,
#   and its distance from exp(λ*t) has to be of second order.
# electromagnetic: the same for cold electrons and light on the spectral mesh.
# Yee: cold electrons and light on the staggered mesh, against the equations without a mesh.
#   Mesh, step and cloud shrink together, and the distance has to be of second order.
# ion sound: Maxwellian ions along the magnetic field, whose Landau damping follows from the
#   plasma dispersion function.
module ImplicitDispersion
using HybridPlasmaPIC, LinearAlgebra, Printf

const AMPLITUDE = 1e-6
const LENGTHS = (4.5, 4.25) # Exact cells keep the total charge of the Yee model exactly zero.
const K = 2pi ./ LENGTHS
const FIELD = [0.6, 0.3, 0.5]
const LIGHT = 3.0
const LIMITS = (; step = 1e-5, order = 0.15, frequency = 0.02, damping = 0.03)

# The matrix of a -> b x a.
cross_matrix(b) = [0 -b[3] b[2]; b[3] 0 -b[1]; -b[2] b[1] 0]
const WAVE = [K..., 0.0]
const CURL = im * cross_matrix(WAVE)
const TURN = -cross_matrix(FIELD) # v -> v x FIELD
unit(n, rows) = Matrix{ComplexF64}(I, n, n)[rows, :]

# The factors of a linear particle shape with the cell d, for particles in the middle of the
# cells: of a gather or a deposit, and of the density for displacements along each axis.
function shape_factors(d)
    gather = prod(cos.(K .* d ./ 2))
    slopes = ntuple(a -> gather / cos(K[a] * d[a] / 2) * 2 * sin(K[a] * d[a] / 2) / d[a], 2)
    return gather, slopes
end
const SMOOTH = (1.0, K) # Without a mesh.

# The state holds the displacement (2), the velocity (3), the magnetic field (3) and, if it
# evolves, the electron pressure. Density, charge and mass are one.
function hybrid_rates((gather, slopes); temperature, gamma)
    n = gamma === nothing ? 8 : 9
    x, v, B = unit(n, 1:2), unit(n, 3:5), unit(n, 6:8)
    density = -im * (slopes[1] * x[1:1, :] + slopes[2] * x[2:2, :])
    pressure = gamma === nothing ? temperature * density : unit(n, 9:9)
    flux = gather * v
    E = -TURN * flux + TURN * (CURL * B) - im * WAVE * pressure
    rates = [v[1:2, :]; gather * E + TURN * v; -CURL * E]
    gamma === nothing && return rates
    # The current has no divergence.
    return [rates; -gamma * temperature * im * transpose(WAVE) * flux]
end

# The state holds the displacement (2), the velocity (3), the part of the electric field across
# the wave vector (3) and the magnetic field (3). The electrons have the charge -1.
function light_rates((gather, slopes))
    x, v, E, B = unit(11, 1:2), unit(11, 3:5), unit(11, 6:8), unit(11, 9:11)
    charge = im * (slopes[1] * x[1:1, :] + slopes[2] * x[2:2, :])
    whole = E - im * WAVE * charge / sum(abs2, WAVE)
    across = I - WAVE * transpose(WAVE) / sum(abs2, WAVE)
    rates = [
        v[1:2, :]
        -(gather * whole + TURN * v)
        across * (LIGHT^2 * CURL * B + gather * v)
        -CURL * whole
    ]
    return rates, whole
end

# The waves with positive frequency, from the slowest to the fastest.
function modes(rates)
    (; values, vectors) = eigen(rates)
    keep = sort(findall(λ -> -imag(λ) > 1e-3, values); by = k -> -imag(values[k]))
    return [(; rate = values[k], vector = vectors[:, k]) for k in keep]
end

# The real wave with the complex amplitude a at the point x.
wave(a, x) = AMPLITUDE * real(a * cis(sum(K .* x)))

# Particles in the middle of the cells with the displacement and the velocity of a wave.
function markers(cells, vector, q)
    d = LENGTHS ./ cells
    p = ParticleSet{2,Float64}(prod(cells); q, m = 1.0)
    fill!(p.weight, prod(d))
    places = [(Tuple(I) .- 0.5) .* d for I in vec(collect(CartesianIndices(cells)))]
    for (i, x) in enumerate(places)
        foreach(a -> p.x[a][i] = mod(x[a] + wave(vector[a], x), LENGTHS[a]), 1:2)
        foreach(c -> p.v[c][i] = wave(vector[2+c], x), 1:3)
    end
    return p, places
end
nodes(cells, shift = (0, 0)) =
    [(Tuple(I) .- 1 .+ shift) .* LENGTHS ./ cells for I in CartesianIndices(cells)]

# The largest difference between the state and a wave with the given amplitudes, relative to
# the wave. Each part is a tuple of an array, its places, its amplitude and its mean value.
function distance(parts)
    error = maximum(((a, x, c, mean),) -> maximum(abs, a .- mean .- wave.(c, x)), parts)
    return error / AMPLITUDE / maximum(part -> abs(part[3]), parts)
end

function start_hybrid(cells, vector; temperature, gamma)
    p, places = markers(cells, vector, 1.0)
    evolving = gamma !== nothing
    closure = evolving ? EvolvingElectrons(gamma) : IsothermalElectrons(temperature)
    st = ImplicitHybridStepper(
        FourierGrid(cells, LENGTHS),
        HybridModel(closure),
        CIC(),
        [p];
        preconditioner = :hall_advection,
        nonlinear_rtol = 1e-12,
    )
    grid = nodes(cells)
    foreach(c -> st.fields.B[c] .= FIELD[c] .+ wave.(vector[5+c], grid), 1:3)
    evolving && (st.fields.pe .= temperature .+ wave.(vector[9], grid))
    species = [p]
    init!(st, species)
    function parts(factor)
        a = factor .* vector
        fields = [(st.fields.B[c], grid, a[5+c], FIELD[c]) for c = 1:3]
        evolving && push!(fields, (st.fields.pe, grid, a[9], temperature))
        return [[(p.v[c], places, a[2+c], 0.0) for c = 1:3]; fields]
    end
    return h -> step!(st, species, h), parts
end

function start_light(cells, vector, electric)
    p, places = markers(cells, vector, -1.0)
    fixed, _ = markers(cells, zero(vector), 1.0)
    species = [p, fixed]
    st = ImplicitEMPICStepper(
        FourierGrid(cells, LENGTHS),
        CIC(),
        species;
        c = LIGHT,
        mobile = [true, false],
        nonlinear_rtol = 1e-12,
    )
    grid = nodes(cells)
    foreach(c -> st.fields.E[c] .= wave.(electric[c], grid), 1:3)
    foreach(c -> st.fields.B[c] .= FIELD[c] .+ wave.(vector[8+c], grid), 1:3)
    init!(st, species)
    function parts(factor)
        a, e = factor .* vector, factor .* electric
        fields = [(st.fields.B[c], grid, a[8+c], FIELD[c]) for c = 1:3]
        append!(fields, [(st.fields.E[c], grid, e[c], 0.0) for c = 1:3])
        return [[(p.v[c], places, a[2+c], 0.0) for c = 1:3]; fields]
    end
    return h -> step!(st, species, h), parts
end

# The electric field along an axis lies between two nodes of that axis, and the magnetic field
# between the nodes of the other axes. The third axis has no cells.
function start_yee(cells, vector, electric)
    p, places = markers(cells, vector, -1.0)
    species = [p]
    st = ImplicitYeeEMPICStepper(
        YeeGrid(cells, LENGTHS; boundaries = (:periodic, :periodic)),
        species;
        shape = map(YeeTriangularCloud, LENGTHS ./ cells),
        c = LIGHT,
        background_charge = 1.0,
        preconditioner = :vacuum_maxwell,
        nonlinear_rtol = 1e-12,
    )
    edges = map(shift -> nodes(cells, shift), ((0.5, 0), (0, 0.5), (0, 0)))
    faces = map(shift -> nodes(cells, shift), ((0, 0.5), (0.5, 0), (0.5, 0.5)))
    foreach(c -> st.fields.E[c] .= wave.(electric[c], edges[c]), 1:3)
    foreach(c -> st.fields.B[c] .= FIELD[c] .+ wave.(vector[8+c], faces[c]), 1:3)
    init!(st, species)
    function parts(factor)
        a, e = factor .* vector, factor .* electric
        fields = [(st.fields.B[c], faces[c], a[8+c], FIELD[c]) for c = 1:3]
        append!(fields, [(st.fields.E[c], edges[c], e[c], 0.0) for c = 1:3])
        return [[(p.v[c], places, a[2+c], 0.0) for c = 1:3]; fields]
    end
    return h -> step!(st, species, h), parts
end

# Collect the comparisons that miss their limit.
const MISSED = String[]
function require(name, value, limit)
    value <= limit || push!(MISSED, @sprintf("%s: %.3g exceeds %.3g", name, value, limit))
    return nothing
end

# Follow one wave for the time `duration` with each number of steps.
function follow(name, start, (; rate), duration, counts)
    distances = map(counts) do count
        advance, parts = start()
        h = duration / count
        foreach(_ -> advance(h), 1:count)
        midpoint = ((1 + rate * h / 2) / (1 - rate * h / 2))^count
        require("$name, $count steps", distance(parts(midpoint)), LIMITS.step)
        distance(parts(exp(rate * duration)))
    end
    order = log2(distances[end-1] / distances[end])
    @printf("%s: ω = %.4f, γ = %+.1e, order %.3f\n", name, -imag(rate), real(rate), order)
    flush(stdout)
    require("$name, order", abs(order - 2), LIMITS.order)
    return nothing
end

function plane_waves()
    cells = (9, 7)
    factors = shape_factors(LENGTHS ./ cells)
    for (name, gamma) in (("isothermal", nothing), ("evolving", 5 / 3))
        setting = (; temperature = 0.5, gamma)
        found = modes(hybrid_rates(factors; setting...))
        length(found) == 3 || error("the hybrid plasma has three waves, not $(length(found))")
        for (k, mode) in enumerate(found)
            start() = start_hybrid(cells, mode.vector; setting...)
            # The slow wave needs a longer time for a phase of about one.
            duration = min(1 / -imag(mode.rate), 4.0)
            follow("hybrid, $name electrons, wave $k", start, mode, duration, (4, 8, 16))
        end
    end
    rates, electric = light_rates(factors)
    found = modes(rates)
    length(found) == 4 || error("the electron plasma has four waves, not $(length(found))")
    for (k, mode) in enumerate(found)
        start() = start_light(cells, mode.vector, electric * mode.vector)
        duration = 1 / -imag(mode.rate)
        follow("electromagnetic, wave $k", start, mode, duration, (4, 8, 16))
    end
    return nothing
end

function yee_waves()
    rates, electric = light_rates(SMOOTH)
    for (k, mode) in enumerate(modes(rates))
        duration = 1 / -imag(mode.rate)
        distances = map((1, 2, 4)) do fine
            advance, parts = start_yee((8, 8) .* fine, mode.vector, electric * mode.vector)
            foreach(_ -> advance(duration / 4fine), 1:4fine)
            distance(parts(exp(mode.rate * duration)))
        end
        order = log2(distances[2] / distances[3])
        text = join((@sprintf("%.2e", x) for x in distances), ", ")
        @printf("Yee, wave %d: ω = %.4f, errors %s, order %.3f\n", k, -imag(mode.rate), text, order)
        flush(stdout)
        require("Yee, wave $k, order", abs(order - 2), LIMITS.order)
    end
    return nothing
end

# The plasma dispersion function solves Z' = -2(1 + ζ*Z) with Z(0) = i*sqrt(π).
function dispersion_function(ζ)
    Z, count = im * sqrt(pi) + 0.0im, 2000
    slope(s, Z) = -2ζ * (1 + s * ζ * Z)
    for k = 1:count
        s, h = (k - 1) / count, 1 / count
        a = slope(s, Z)
        b = slope(s + h / 2, Z + h / 2 * a)
        c = slope(s + h / 2, Z + h / 2 * b)
        d = slope(s + h, Z + h * c)
        Z += h / 6 * (a + 2b + 2c + d)
    end
    return Z
end

# The root of 1 + ζ*Z(ζ) = -1/ratio with the ratio of electron and ion temperature.
function sound_root(ratio)
    ζ = sqrt((ratio + 3) / 2) - 0.3im
    for _ = 1:50
        Z = dispersion_function(ζ)
        slope = Z - 2ζ * (1 + ζ * Z)
        ζ -= (1 + ζ * Z + 1 / ratio) / slope
    end
    abs(1 + ζ * dispersion_function(ζ) + 1 / ratio) < 1e-10 || error("no root of ion sound")
    return ζ
end

# Every velocity of a regular grid fills the box with equal distances. The mesh reduces the
# electric force by the square of the cloud's Fourier transform. A separate explicit program finds
# the damping of the theory within 0.5% with these markers. With two markers per cell and velocity
# their lattice changes it by 8%.
function ion_sound()
    ratio, cells, per_cell, speeds = 6.0, 32, 8, 240
    count, k = cells * per_cell, 1.0
    L, reach = 2pi / k, 5.0
    p = ParticleSet{1,Float64}(count * speeds; q = 1.0, m = 1.0)
    grid = [reach * (2j - 1 - speeds) / speeds for j = 1:speeds]
    share = exp.(-grid .^ 2 ./ 2) ./ sum(exp.(-grid .^ 2 ./ 2))
    for (i, I) in enumerate(CartesianIndices((count, speeds)))
        x = (I[1] - 0.5) * L / count
        p.x[1][i], p.v[1][i] = x, grid[I[2]]
        p.v[2][i] = p.v[3][i] = 0
        p.weight[i] = L / count * share[I[2]] * (1 + 1e-4 * cos(k * x))
    end
    species = [p]
    st = ImplicitHybridStepper(
        FourierGrid((cells,), (L,)),
        HybridModel(IsothermalElectrons(ratio)),
        CIC(),
        species;
        preconditioner = :hall_advection,
    )
    fill!(st.fields.B[1], 1.0)
    init!(st, species)
    amplitude() = 2 / cells * sum(st.fields.n[i] * cos(k * (i - 1) * L / cells) for i = 1:cells)
    h, history = 0.05, [amplitude()]
    for _ = 1:160
        step!(st, species, h)
        push!(history, amplitude())
    end
    # A decaying oscillation obeys x[j+m] = a*x[j] - b*x[j-m]. The other roots of the kinetic
    # equation have died out at the time 2.
    m, middle = 8, 49:153
    fit = [history[middle] -history[middle.-m]] \ history[middle.+m]
    root = fit[1] / 2 + im * sqrt(complex(fit[2] - fit[1]^2 / 4))
    measured = log(root) / (m * h)
    filter = (sin(k * L / cells / 2) / (k * L / cells / 2))^4
    exact = k * sqrt(2) * sound_root(ratio * filter)
    errors = (abs(imag(measured) / real(exact) - 1), abs(real(measured) / imag(exact) - 1))
    @printf("ion sound: ω = %.4f and γ = %.4f, ", imag(measured), real(measured))
    @printf("theory %.4f and %.4f\n", real(exact), imag(exact))
    require("ion sound, frequency", errors[1], LIMITS.frequency)
    require("ion sound, damping", errors[2], LIMITS.damping)
    return nothing
end

function main()
    plane_waves()
    yee_waves()
    ion_sound()
    isempty(MISSED) || error("missed limits:\n" * join(MISSED, "\n"))
    return nothing
end
end

ImplicitDispersion.main()
