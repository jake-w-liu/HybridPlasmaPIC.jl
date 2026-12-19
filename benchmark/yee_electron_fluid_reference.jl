# julia --startup-file=no --threads=1 --project=. benchmark/yee_electron_fluid_reference.jl
module YeeElectronFluidReference
using HybridPlasmaPIC
using LinearAlgebra

# References for YeeColdElectronFluid, derived from the moment equations
#   n' = -div(n u),   (m n u)' = -div(m n u u + P) + q n (E + u x B),
#   P' = -div(u P) - P.grad u - (P.grad u)^T + (q/m)(P x B + transpose)
#        + nu_iso (tr P/3 - P) + nu_gyro (gyrotropic(P) - P)
#        + (2 kappa/3) lap(P/n),
# with Maxwell's equations and current q n u. The scalar closures replace P by
# K n^2, or by (gamma-1) U with U' = -div(u U) - p div u + kappa lap(T).
#
# `grid_map` is the symbol of one step of the documented split for exp(ikx):
# half kick, conservative transport, Yee fields, heat, half kick. It is built
# here from K = 2 sin(k dx/2)/dx, D = sin(k dx)/dx and the edge average
# cos(k dx/2), without calling the package. `generator` is the continuum one.
#
# Gates, fixed before any result:
# - Rusanov speeds depend on the state, so a run at amplitude eps matches the
#   frozen linear map to O(eps). LINEAR_FACTOR is that constant.
# - At rest the cold number flux is h (u_i + u_j)/2 times the uniform density.
#   Donor mixing is second order in amplitude, so all cold modes are centered,
#   hence order 2. Their error is below (k dx)^2/8 at N = 64. A flux split by
#   nodal velocity signs is not linear at rest and misses the grid map.
# - Rusanov diffusion a dx/2 makes warm modes order 1. With a near 1.2 its
#   damping over the run is a dx k^2 T/2 = 0.023 at N = 64, half of WARM_LIMIT.
# - Each control changes one term of the grid map and must miss the run by
#   CONTROL_MISS, over a thousand times the admitted linear disagreement.
const EPSILON = 2.0^-20
const LINEAR_FACTOR = 4
const ORDER_BAND = 0.1
const COLD_LIMIT = (2pi / 64)^2 / 8
const WARM_LIMIT = 0.05
const CONTROL_MISS = 0.005

const LENGTH = 2pi
const MASS = 0.25
const CHARGE = -1.0
const LIGHT = 2.0
const DURATION = pi / 8
const OBLIQUE = (0.75, 0.5, 0.0)
const COMPONENTS = ((1, 1), (2, 2), (3, 3), (1, 2), (1, 3), (2, 3))
# Number density, momentum, thermal rows, then Ex, Ey, Ez, By and Bz.
const AMPLITUDE = ComplexF64[
    0.5-0.25im,
    0.75+0.5im,
    -0.5+0.25im,
    0.25-0.75im,
    0.5+0.5im,
    -0.25-0.5im,
    0.75-0.25im,
    -0.5+0.75im,
    0.25+0.25im,
    -0.75+0.5im,
    0.5-0.5im,
    0.25+0.75im,
    -0.25+0.5im,
    0.75-0.5im,
    0.5+0.25im,
]

matrix(p) = [p[1] p[4] p[5]; p[4] p[2] p[6]; p[5] p[6] p[3]]
entries(M) = [M[a, b] for (a, b) in COMPONENTS]
# cross(v) * x = x x v, the rotation generator of a charge in field v.
cross_matrix(v) = [0 v[3] -v[2]; -v[3] 0 v[1]; v[2] -v[1] 0]
cayley(t) = (I - cross_matrix(t)) \ (I + cross_matrix(t))
# The documented positive relaxation factor for a duration x = nu dt.
retention(x) = 1 / (1 + x + x^2 / 2)

function gyrotropic(parallel, perpendicular, B)
    b = normalize(collect(B))
    return entries(perpendicular * Matrix(1.0I, 3, 3) + (parallel - perpendicular) * b * b')
end

# First-order change of the gyrotropic projection of T0 + A in field B0 + b.
function projected(A, T0, B0, b)
    norm2 = sum(abs2, B0)
    axis = B0 * transpose(B0) / norm2
    parallel0 = sum(axis .* T0)
    perpendicular0 = (tr(T0) - parallel0) / 2
    tilt = (b * transpose(B0) + B0 * transpose(b)) / norm2 - 2 * sum(b .* B0) / norm2 * axis
    parallel = sum(axis .* A) + sum(tilt .* T0)
    perpendicular = (tr(A) - parallel) / 2
    return perpendicular * Matrix(1.0I, 3, 3) +
           (parallel - perpendicular) * axis +
           (parallel0 - perpendicular0) * tilt
end

thermal_rows(law) = length(law.thermal)
function basis_map(f, count)
    identity = Matrix{ComplexF64}(I, count, count)
    return reduce(hcat, [f(identity[:, j]) for j = 1:count])
end

const PARAMETERS = (
    mass = MASS,
    field = OBLIQUE,
    gamma = 0.0,
    pressure_coefficient = 0.0,
    thermal = Float64[],
    conductivity = 0.0,
    isotropization = 0.0,
    gyrotropization = 0.0,
)

# Longitudinal flux row (m n u u + P)_x and the sound speed of each closure.
function pressure_row(law, n, thermal)
    iszero(law.pressure_coefficient) || return [2 * law.pressure_coefficient * n, 0, 0]
    isempty(thermal) && return zeros(ComplexF64, 3)
    length(thermal) == 1 && return [(law.gamma - 1) * thermal[1], 0, 0]
    return thermal[[1, 4, 5]]
end

function sound_speed(law)
    iszero(law.pressure_coefficient) || return sqrt(2 * law.pressure_coefficient / law.mass)
    isempty(law.thermal) && return 0.0
    length(law.thermal) == 1 &&
        return sqrt(law.gamma * (law.gamma - 1) * law.thermal[1] / law.mass)
    return sqrt(3 * law.thermal[1] / law.mass)
end

# Divergence of the thermal flux per unit ik at n = 1 and zero flow.
function thermal_flux(law, velocity)
    isempty(law.thermal) && return ComplexF64[]
    length(law.thermal) == 1 && return [law.gamma * law.thermal[1] * velocity[1]]
    T0 = matrix(law.thermal)
    return [
        velocity[1] * T0[a, b] + velocity[a] * T0[b, 1] + velocity[b] * T0[a, 1] for
        (a, b) in COMPONENTS
    ]
end

heat_factor(law) = length(law.thermal) == 1 ? law.gamma - 1 : 2 / 3

function generator(law, k)
    rows = thermal_rows(law)
    e = 4 + rows
    B0 = collect(law.field)
    spin = CHARGE / law.mass
    return basis_map(9 + rows) do y
        n, momentum, thermal = y[1], y[2:4], y[5:e]
        E, b = y[(e+1):(e+3)], [0; y[(e+4):(e+5)]]
        velocity = momentum ./ law.mass
        current = CHARGE .* velocity
        force = CHARGE .* E .+ spin .* (cross_matrix(B0) * momentum)
        heating = -im * k .* thermal_flux(law, velocity)
        if rows > 0
            heating .-=
                law.conductivity * heat_factor(law) * k^2 .* (thermal .- law.thermal .* n)
        end
        if rows == 6
            A, T0 = matrix(thermal), matrix(law.thermal)
            turn = spin .* (cross_matrix(B0) * A + cross_matrix(b) * T0)
            source = turn + transpose(turn)
            source += law.isotropization * (tr(A) / 3 * I - A)
            source += law.gyrotropization * (projected(A, T0, B0, b) - A)
            heating .+= entries(source)
        end
        return [
            -im * k * velocity[1]
            force .- im * k .* pressure_row(law, n, thermal)
            heating
            -current[1]
            -im * k * LIGHT^2 * b[3] - current[2]
            im * k * LIGHT^2 * b[2] - current[3]
            im * k * E[3]
            -im * k * E[2]
        ]
    end
end

function half_kick(law, y, h, average)
    e = 4 + thermal_rows(law)
    B0 = collect(law.field)
    scale = CHARGE / law.mass * h / 4
    R = cayley(scale .* B0)
    E = [average * y[e+1], y[e+2], y[e+3]]
    b = [0; average .* y[(e+4):(e+5)]]
    out = copy(y)
    impulse = CHARGE * h / 4 .* E
    out[2:4] .= R * (y[2:4] .+ impulse) .+ impulse
    if thermal_rows(law) == 6
        A, T0 = matrix(y[5:10]), matrix(law.thermal)
        # Differentiate (I - S) R = I + S at the base field.
        dR = (I - cross_matrix(scale .* B0)) \ (cross_matrix(scale .* b) * (R + I))
        rotated = R * A * transpose(R) + dR * T0 * transpose(R) + R * T0 * transpose(dR)
        gyro = retention(law.gyrotropization * h / 2)
        isotropic = retention(law.isotropization * h / 2)
        relaxed = gyro * rotated + (1 - gyro) * projected(A, T0, B0, b)
        out[5:10] .= entries(isotropic * relaxed + (1 - isotropic) * tr(A) / 3 * I)
    end
    return out
end

function grid_map(law, k, dx, h)
    rows = thermal_rows(law)
    e = 4 + rows
    K, D, average = 2 * sin(k * dx / 2) / dx, sin(k * dx) / dx, cos(k * dx / 2)
    speed = sound_speed(law)
    damping = speed * h * dx / 2 * K^2
    return basis_map(9 + rows) do column
        y = half_kick(law, column, h, average)
        n, momentum, thermal = y[1], y[2:4], y[5:e]
        velocity = momentum ./ law.mass
        z = copy(y)
        number = h * (average * velocity[1] - speed * im * K * dx * n / 2)
        z[1] = n - im * K * number
        # Cold momentum flux at rest is second order in amplitude.
        if !iszero(speed)
            z[2:4] .= momentum .- im * D * h .* pressure_row(law, n, thermal) .- damping .* momentum
            z[5:e] .= thermal .- im * D * h .* thermal_flux(law, velocity) .- damping .* thermal
        end
        transverse = CHARGE * h .* (momentum[2:3] .+ z[3:4]) ./ (2 * law.mass)
        Ex, Ey, Ez, By, Bz = y[(e+1):(e+5)]
        By += h / 2 * im * K * Ez
        Bz -= h / 2 * im * K * Ey
        Ex -= CHARGE * number
        Ey -= h * LIGHT^2 * im * K * Bz + transverse[1]
        Ez += h * LIGHT^2 * im * K * By - transverse[2]
        By += h / 2 * im * K * Ez
        Bz -= h / 2 * im * K * Ey
        z[(e+1):(e+5)] .= (Ex, Ey, Ez, By, Bz)
        if rows > 0
            coefficient = h * law.conductivity * heat_factor(law) * K^2
            z[5:e] .-= coefficient .* (z[5:e] .- law.thermal .* z[1])
        end
        return half_kick(law, z, h, average)
    end
end

wave(a, x) = real(a * cis(x))
project(values, x) = 2 * sum(v * cis(-z) for (v, z) in zip(values, x)) / (length(x) * EPSILON)

# Opposite half-periods cancel exactly, and multiples of 2^-50 add to one
# without rounding, so the initial charge is exactly neutral.
function neutral_density(f, N)
    half = [round(f(LENGTH * (i - 1) / N) * 2.0^50) / 2.0^50 for i = 1:(N÷2)]
    return 1 .+ [half; -half]
end

function seed!(model, law, y, nodes, edges)
    e = 4 + thermal_rows(law)
    model.density .= neutral_density(x -> EPSILON * wave(y[1], x), length(nodes))
    for c = 1:3
        model.momentum[c] .= EPSILON .* wave.(y[1+c], nodes)
    end
    stores = thermal_rows(law) == 0 ? () : storage(model)
    for (j, store) in enumerate(stores)
        store .= law.thermal[j] .+ EPSILON .* wave.(y[4+j], nodes)
    end
    fill!(model.fields.B[1], law.field[1])
    for c = 2:3
        model.fields.E[c] .= EPSILON .* wave.(y[e+c], nodes)
        model.fields.B[c] .= law.field[c] .+ EPSILON .* wave.(y[e+2+c], edges)
    end
    return init!(model)
end

storage(model) =
    model.internal_energy === nothing ? yee_electron_pressure_tensor(model) :
    (model.internal_energy,)

function measured_mode(model, law, nodes, edges)
    result = [project(model.density .- 1, nodes)]
    append!(result, [project(p, nodes) for p in model.momentum])
    stores = thermal_rows(law) == 0 ? () : storage(model)
    append!(result, [project(s .- law.thermal[j], nodes) for (j, s) in enumerate(stores)])
    push!(result, project(model.fields.E[1], edges))
    append!(result, [project(model.fields.E[c], nodes) for c = 2:3])
    append!(result, [project(model.fields.B[c] .- law.field[c], edges) for c = 2:3])
    return result
end

function dispersion(name, changes, options, controls; order, limit)
    law = merge(PARAMETERS, changes)
    rows = thermal_rows(law)
    e = 4 + rows
    coarse = NaN
    for N in (16, 32, 64)
        dx = LENGTH / N
        steps = N ÷ 2
        h = DURATION / steps
        nodes = [(i - 1) * dx for i = 1:N]
        edges = nodes .+ dx / 2
        y = AMPLITUDE[1:(9+rows)]
        continuum = copy(y)
        # Gauss: i K Ex = q n on the grid and i k Ex = q n in the continuum.
        y[e+1] = CHARGE * y[1] / (im * 2 * sin(dx / 2) / dx)
        continuum[e+1] = CHARGE * y[1] / im
        model = YeeColdElectronFluid(
            YeeGrid((N,), (LENGTH,); boundaries = (:periodic,));
            ion_charge = ones(N),
            electron_mass = MASS,
            electron_charge = CHARGE,
            c = LIGHT,
            options...,
        )
        seed!(model, law, y, nodes, edges)
        for _ = 1:steps
            step!(model, h)
        end
        measured = measured_mode(model, law, nodes, edges)
        exact = exp(DURATION * generator(law, 1.0)) * continuum
        scale = maximum(abs, exact)
        miss(target) = maximum(abs, measured .- target) / scale
        agreement = miss(grid_map(law, 1.0, dx, h)^steps * y)
        error = miss(exact)
        misses = map(controls) do change
            miss(grid_map(merge(law, change), 1.0, dx, h)^steps * y)
        end
        receipt = yee_cold_electron_diagnostics(model)
        observed = log2(coarse / error)
        println((; name, N, steps, agreement, error, order = observed, controls = misses))
        println((; name, N, measured, gauss = Float64(receipt.gauss_error)))
        @assert agreement < LINEAR_FACTOR * EPSILON
        @assert minimum(misses) > CONTROL_MISS
        isnan(coarse) || @assert abs(observed - order) < ORDER_BAND
        coarse = error
    end
    @assert coarse < limit
    return nothing
end

function waves()
    common = (heavier = (mass = 1.1 * MASS,), reversed_field = (field = map(-, OBLIQUE),))
    axial = (0.75, 0.0, 0.0)
    dispersion(
        :cold_axial,
        (field = axial,),
        (;),
        (heavier = common.heavier, reversed_field = (field = map(-, axial),));
        order = 2,
        limit = COLD_LIMIT,
    )
    dispersion(:cold_oblique, (;), (;), common; order = 2, limit = COLD_LIMIT)
    dispersion(
        :barotropic,
        (pressure_coefficient = 0.125,),
        (pressure_coefficient = 0.125,),
        merge(common, (softer = (pressure_coefficient = 0.0625,),));
        order = 1,
        limit = WARM_LIMIT,
    )
    dispersion(
        :adiabatic,
        (gamma = 5 / 3, thermal = [0.1875], conductivity = 0.125),
        (adiabatic_index = 5 / 3, electron_conductivity = 0.125),
        merge(common, (no_conduction = (conductivity = 0.0,),));
        order = 1,
        limit = WARM_LIMIT,
    )
    gyro = (
        thermal = gyrotropic(0.125, 0.09375, OBLIQUE),
        conductivity = 0.125,
        gyrotropization = 0.5,
    )
    dispersion(
        :gyrotropic_tensor,
        gyro,
        (
            ten_moment = true,
            electron_conductivity = 0.125,
            electron_gyrotropization_rate = 0.5,
        ),
        merge(
            common,
            (no_conduction = (conductivity = 0.0,), no_relaxation = (gyrotropization = 0.0,)),
        );
        order = 1,
        limit = WARM_LIMIT,
    )
    dispersion(
        :isotropic_tensor,
        (
            thermal = gyrotropic(0.125, 0.125, OBLIQUE),
            isotropization = 0.5,
            gyrotropization = 0.25,
        ),
        (
            ten_moment = true,
            electron_isotropization_rate = 0.5,
            electron_gyrotropization_rate = 0.25,
        ),
        merge(
            common,
            (
                no_isotropization = (isotropization = 0.0,),
                no_gyrotropization = (gyrotropization = 0.0,),
            ),
        );
        order = 1,
        limit = WARM_LIMIT,
    )
    return nothing
end

# Newton solve for the label z of position x under x = z + f(z), |f'| < 1.
function label(f, df, x)
    z = x
    for _ = 1:60
        z -= (z + f(z) - x) / (1 + df(z))
    end
    @assert abs(z + f(z) - x) < 1e-12
    return z
end

# Nonlinear cold oscillation in uniform ions. A displacement X(z) sin(wt)
# with w^2 = q^2 n0/m solves the full equations until trajectories cross:
#   n = 1/(1 + X' sin wt),  u = X w cos wt,  E = -m w^2 X sin(wt)/q.
# Each face moves the upwind density with the mean of its two velocities and
# swaps equal amounts of fluid, so the velocity diffusion is dx (u^2/D + D)/4
# with D = max|u| <= a. It is smooth through u = 0, and all errors are first
# order at every node, including x = 0 where the flow diverges and x = pi where
# it converges. Two faulty fluxes would leave a density error of fixed size at
# those nodes: a donor split by nodal velocities, whose inflow is twice too
# large or zero, and donor mixing alone, whose diffusion |u| dx/2 has a kink.
#
# Diffusion of at most a dx/2 over the time T moves values by less than a dx T,
# which bounds every error on every mesh. The finest bound is below
# OSCILLATION_LIMIT. The second-order terms still reach a tenth of the leading
# velocity error between 64 and 128 cells. That order is printed, and the band
# applies from 128 cells.
const OSCILLATION_LIMIT = 0.01
function cold_oscillation()
    a, duration = 0.25, 1.5
    s, c = sincos(duration)
    coarse = nothing
    for N in (64, 128, 256, 512)
        dx = LENGTH / N
        nodes = [(i - 1) * dx for i = 1:N]
        model = YeeColdElectronFluid(
            YeeGrid((N,), (LENGTH,); boundaries = (:periodic,));
            ion_charge = ones(N),
            electron_mass = 1.0,
        )
        fill!(model.density, 1.0)
        model.momentum[1] .= a .* sin.(nodes)
        init!(model)
        # Half of the vacuum limit dx/c at c = 1.
        steps = ceil(Int, 2 * duration / dx)
        for _ = 1:steps
            step!(model, duration / steps)
        end
        labels(x) = label(z -> a * s * sin(z), z -> a * s * cos(z), x)
        at_nodes, at_edges = labels.(nodes), labels.(nodes .+ dx / 2)
        density = 1 ./ (1 .+ a .* s .* cos.(at_nodes))
        flow = model.momentum[1] ./ model.density
        miss = abs.(model.density .- density)
        error = (
            mean_density = sum(miss) / N,
            peak_density = maximum(miss),
            velocity = maximum(abs, flow .- a .* c .* sin.(at_nodes)),
            field = maximum(abs, model.fields.E[1] .- a .* s .* sin.(at_edges)),
        )
        sign_change = (diverging = miss[1], converging = miss[N÷2+1])
        order = coarse === nothing ? nothing : map((x, y) -> log2(x / y), coarse, error)
        # Without the restoring field the fluid would keep its opening speed.
        free = [label(z -> a * duration * sin(z), z -> a * duration * cos(z), x) for x in nodes]
        control = maximum(abs, flow .- a .* sin.(free))
        println((; cold_oscillation = N, steps, error, sign_change, order, control))
        @assert control > 10 * OSCILLATION_LIMIT
        @assert maximum(error) < a * dx * duration
        N < 256 || @assert all(p -> abs(p - 1) < ORDER_BAND, order)
        coarse = error
    end
    @assert maximum(coarse) < OSCILLATION_LIMIT
    return nothing
end

# Compression work without fields. For Pxx = A n^3 the waves u +- s with
# s^2 = 3 Pxx/(m n) are straight characteristics of the ten-moment equations
# and of a gamma = 3 gas. With no shear Pyy, Pzz and Pyz stay proportional to
# n. The kinetic energy lost equals the gain of int Pxx/2. A charge of -2^-30
# gives an electric force near 1e-18, far below rounding. Rusanov order is 1.
# The energy exchange is a small difference, so its relative limit is larger.
#
# Without compression work each parcel would keep its opening Pxx/n = A n0^2.
# The parcel at x = 0 never moves, so there the faulty pressure is A n n0(0)^2
# without a trajectory solve. The run must miss it by ten times FLOW_LIMIT. At
# time 0.5 the exact miss is 0.104, only just enough. At 0.625 it is 0.124.
const FLOW_LIMIT = 0.01
const WORK_LIMIT = 0.08
function compression(tensor)
    A, duration, charge = 0.25, 0.625, 2.0^-30
    sound = sqrt(3A)
    density(x) = 1 + 0.3 * cos(x)
    velocity(x) = 0.2 * sin(x)
    function exact(x)
        rays = map((1, -1)) do side
            speed(z) = velocity(z) + side * sound * density(z)
            slope(z) = 0.2 * cos(z) - side * sound * 0.3 * sin(z)
            return speed(label(z -> duration * speed(z), z -> duration * slope(z), x))
        end
        return (rays[1] - rays[2]) / (2 * sound), (rays[1] + rays[2]) / 2
    end
    # The trapezoidal rule is spectrally accurate for these periodic integrals.
    fine = [LENGTH * j / 4096 for j = 0:4095]
    gain = A / 2 * LENGTH / 4096 * sum(first(exact(x))^3 - density(x)^3 for x in fine)
    kinetic(n, u) = n * u^2 / 2
    loss =
        LENGTH / 4096 *
        sum(kinetic(exact(x)...) - kinetic(density(x), velocity(x)) for x in fine)
    @assert abs(gain + loss) < 1e-10 && abs(gain) > 0.05
    passive = (0.0, 0.2, 0.4, 0.0, 0.0, 0.02)
    coarse = nothing
    for N in (32, 64, 128)
        nodes = [LENGTH * (i - 1) / N for i = 1:N]
        closure = tensor ? (ten_moment = true,) : (adiabatic_index = 3.0,)
        model = YeeColdElectronFluid(
            YeeGrid((N,), (LENGTH,); boundaries = (:periodic,));
            ion_charge = fill(charge, N),
            electron_mass = 1.0,
            electron_charge = -charge,
            closure...,
        )
        model.density .= neutral_density(x -> 0.3 * cos(x), N)
        model.momentum[1] .= model.density .* velocity.(nodes)
        if tensor
            for (j, store) in enumerate(yee_electron_pressure_tensor(model))
                store .= j == 1 ? A .* model.density .^ 3 : passive[j] .* model.density
            end
        else
            model.internal_energy .= A .* model.density .^ 3 ./ 2
        end
        init!(model)
        # The step is 2/N, below a third of the vacuum limit dx/c = 2pi/N.
        steps = 5N ÷ 16
        for _ = 1:steps
            step!(model, duration / steps)
        end
        target = exact.(nodes)
        n, u = first.(target), last.(target)
        receipt = yee_cold_electron_diagnostics(model).cumulative
        stores = tensor ? yee_electron_pressure_tensor(model) : nothing
        pressure = tensor ? stores[1] : 2 .* model.internal_energy
        error = (
            density = maximum(abs, model.density .- n),
            velocity = maximum(abs, model.momentum[1] ./ model.density .- u),
            pressure = maximum(abs, pressure .- A .* n .^ 3),
            work = abs(Float64(receipt.internal_change) / gain - 1),
        )
        if tensor
            # Pxy and Pxz start at zero and no term can create them here.
            @assert maximum(abs, stores[4]) < 1e-14 && maximum(abs, stores[5]) < 1e-14
            side = maximum(maximum(abs, stores[j] .- passive[j] .* n) for j in (2, 3, 6))
            error = merge(error, (; side))
        end
        # The first node is the stagnation point x = 0.
        control = abs(pressure[1] - A * n[1] * density(0.0)^2)
        total = Float64(receipt.physical_total_change)
        order = coarse === nothing ? nothing : map((a, b) -> log2(a / b), coarse, error)
        println((; compression = tensor ? :tensor : :adiabatic, N, error, order, total, control))
        println((; gain, internal = Float64(receipt.internal_change)))
        # A step rounds each stored value below two a few times. Eight covers
        # momentum, density, the three diagonal pressures and both kicks.
        @assert abs(total) < 8 * steps * LENGTH * eps(1.0)
        @assert control > 10 * FLOW_LIMIT
        order === nothing || @assert all(p -> abs(p - 1) < ORDER_BAND, order)
        coarse = error
    end
    @assert coarse.work < WORK_LIMIT
    @assert all(name -> name === :work || coarse[name] < FLOW_LIMIT, keys(coarse))
    return nothing
end

# A uniform tensor obeys a linear ODE for fixed n, B and trace. Its solution
# is a matrix exponential, and S = log(det P)/2 per particle must grow. Two
# half kicks per step are symmetric, so the order is 2. The fastest turn is at
# 2|q|B/m = 4.5, with phase error (4.5/64)^2/12 * 4.5 = 0.002 at 32 steps.
# The local rate laws C n/T^(3/2) are constant here because the source keeps
# the trace, so matching coefficients must reproduce the fixed-rate reference.
const SOURCE_LIMIT = 0.002
function tensor_source(local_law)
    mass, field = 0.5, [0.6, 0.8, 0.5]
    isotropization, gyrotropization = 0.5, 0.8
    opening = [2.0, 1.2, 0.7, 0.3, -0.25, 0.2]
    function final(; charge = CHARGE, iso = isotropization, gyro = gyrotropization)
        A = basis_map(6) do p
            P = matrix(p)
            turn = charge / mass .* (cross_matrix(field) * P)
            still = projected(P, zeros(3, 3), field, zeros(3))
            entries(turn + transpose(turn) + iso * (tr(P) / 3 * I - P) + gyro * (still - P))
        end
        return real.(exp(A) * opening)
    end
    entropy(p) = log(det(matrix(p))) / 2
    target = final()
    gain = entropy(target) - entropy(opening)
    @assert gain > 0.1
    controls = (
        reversed = maximum(abs, final(; charge = -CHARGE) .- target),
        no_isotropization = maximum(abs, final(; iso = 0.0) .- target),
        no_gyrotropization = maximum(abs, final(; gyro = 0.0) .- target),
    )
    println((; tensor_source = target, gain, controls))
    @assert minimum(controls) > 50 * SOURCE_LIMIT
    temperature = sum(opening[1:3]) / 3
    rates = if local_law
        (
            electron_isotropization_rate = (coefficient = isotropization * temperature^1.5,),
            # The unbounded rate exceeds the cap, which must then apply.
            electron_gyrotropization_rate = (
                coefficient = 10 * temperature^1.5,
                maximum_rate = gyrotropization,
            ),
        )
    else
        (
            electron_isotropization_rate = isotropization,
            electron_gyrotropization_rate = gyrotropization,
        )
    end
    coarse = nothing
    for steps in (8, 16, 32)
        model = YeeColdElectronFluid(
            YeeGrid((2,), (4.0,); boundaries = (:periodic,));
            ion_charge = ones(2),
            electron_mass = mass,
            electron_charge = CHARGE,
            ten_moment = true,
            rates...,
        )
        fill!(model.density, 1.0)
        pressure = yee_electron_pressure_tensor(model)
        foreach((store, p) -> fill!(store, p), pressure, opening)
        foreach((store, b) -> fill!(store, b), model.fields.B, field)
        init!(model)
        for _ = 1:steps
            step!(model, 1 / steps)
        end
        @assert all(p -> all(iszero, p), model.momentum)
        closing = [store[1] for store in pressure]
        @assert closing == [store[2] for store in pressure]
        # Each half kick rounds three diagonal entries below four once.
        @assert abs(sum(closing[1:3]) - 3temperature) < 2 * steps * 3 * eps(2.0)
        error = (
            pressure = maximum(abs, closing .- target),
            entropy = abs((entropy(closing) - entropy(opening)) / gain - 1),
        )
        order = coarse === nothing ? nothing : map((a, b) -> log2(a / b), coarse, error)
        println((; local_law, steps, closing, error, order))
        order === nothing || @assert all(p -> abs(p - 2) < ORDER_BAND, order)
        coarse = error
    end
    @assert maximum(coarse) < SOURCE_LIMIT
    return nothing
end

function main()
    println((; julia = VERSION, epsilon = EPSILON, duration = DURATION))
    tensor_source(false)
    tensor_source(true)
    compression(false)
    compression(true)
    cold_oscillation()
    waves()
    return nothing
end

main()
end
