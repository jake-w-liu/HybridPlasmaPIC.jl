# julia --startup-file=no --threads=1 --project=. benchmark/quasineutral_inertial_reference.jl
module QuasineutralInertialReference
using HybridPlasmaPIC
using LinearAlgebra

# References for QuasineutralInertialHybrid, derived from the fluid equations
#   V_s' = (q_s/M_s)(E + V_s x B + G_s),  n u = sum_s rho_s V_s - curl B,
#   n E = -n u x B - grad p - m d(n u)/dt + advection - sum_s rho_s G_s,
#   G_s = m [nu_perp D + (nu_par - nu_perp) b b.D],  D = u - V_s,
#   U' = -div(U u) - p div u + div(K_xx grad T) + sum_s rho_s D.G_s,
# with rho_s the ion charge density, p = (gamma-1) U and T = p/n.
#
# Eliminating d(n u)/dt with the ion equation and Faraday gives, for a mode
# exp(ikx) about ions at rest,
#   [n + m sum_s rho_s q_s/M_s + m K^2 (y,z only)] E = known load,
# which `symbol` assembles below for both the continuum and the grid.
#
# On the grid the differences and the spline gather become even real factors:
#   K = 2 sin(k dx/2)/dx for staggered and D = sin(k dx)/dx for centered ones.
# Markers sit where each spline is smooth: cell centres for CIC and PCS and
# nodes for TSC. Their weights there are (1,1)/2, (1,6,1)/8 and (1,23,23,1)/48.
#
# Gates, fixed before any result:
# - Classical RK4 on a linear system is the degree-four Taylor polynomial of
#   h A. The run must match it up to the O(eps^2) response of the k mode to a
#   perturbation of size eps, here with constant LINEAR_FACTOR.
# - All symbols are even in k dx, so the distance to the continuum is
#   C2 (k dx)^2 + C4 (k dx)^4. The coarsest (k dx)^2 = 0.62 sets ORDER_BAND.
# - MODE_LIMIT is (k dx)^2/4 at N = 32.
# - Each control omits or reverses one term and must miss by CONTROL_MISS.
const EPSILON = 2.0^-12
const LINEAR_FACTOR = 16
const ORDER_BAND = 0.25
const MODE_LIMIT = 0.01
const CONTROL_MISS = 0.02

const LENGTH = 8.0
const WAVENUMBER = 2pi / LENGTH
const DURATION = 1.0
const STEPS = 8
const GAMMA = 5 / 3
const MASS = 0.25
const INTERNAL = 0.75
const FIELD = (0.75, 0.5, 0.0)
const CONDUCTIVITY = 0.25
# Charge, mass and charge density of each ion population.
const IONS = ((q = 1.0, M = 1.0, rho = 0.5), (q = 2.0, M = 4.0, rho = 0.5))
const RATES = ((parallel = 0.25, perpendicular = 1.0), (parallel = 0.5, perpendicular = 0.125))
# Displacement and velocity of both ions, then U, By and Bz.
const AMPLITUDE = ComplexF64[
    0.5+0.25im,
    0.75-0.5im,
    -0.25+1im,
    0.5-0.75im,
    -0.25+0.5im,
    -0.5+0.25im,
    1-0.25im,
    0.25+0.75im,
    0.5-0.5im,
    0.75+0.25im,
    -0.5+0.5im,
]

# Magnetized drag adds no force on a drift parallel to b beyond nu_par.
function drag_vector(rate, mass, direction, drift)
    aligned = (rate.parallel - rate.perpendicular) * sum(direction .* drift)
    return mass .* (rate.perpendicular .* drift .+ aligned .* direction)
end

curl_product(a, b) = [
    a[2] * b[3] - a[3] * b[2],
    a[3] * b[1] - a[1] * b[3],
    a[1] * b[2] - a[2] * b[1],
]

grid_factors(::Nothing, k, dx) = (K = k, D = k, gather = 1.0, flux = 1.0)
function grid_factors(shape, k, dx)
    half = k * dx / 2
    gather, flux = if shape isa CIC
        cos(half), 1.0
    elseif shape isa TSC
        (3 + cos(2half)) / 4, cos(half)
    else
        (23 * cos(half) + cos(3half)) / 24, (3 + cos(2half)) / 4
    end
    return (; K = 2 * sin(half) / dx, D = sin(2half) / dx, gather, flux)
end

# Generator of the linear mode. `shape = nothing` selects the continuum.
function symbol(
    shape,
    k,
    dx;
    ions = IONS,
    mass = MASS,
    field = FIELD,
    gamma = GAMMA,
    internal = INTERNAL,
    rates = RATES,
    conductivity = CONDUCTIVITY,
)
    (; K, D, gather, flux) = grid_factors(shape, k, dx)
    count = length(ions)
    B0 = collect(Float64, field)
    direction = iszero(norm(B0)) ? B0 : normalize(B0)
    n = sum(ion.rho for ion in ions)
    pressure = (gamma - 1) * internal
    response = n + mass * gather^2 * sum(ion.rho * ion.q / ion.M for ion in ions)
    inertia = response .+ mass * K^2 .* [0, 1, 1]
    function rate(y)
        velocity = [y[(4s-2):(4s)] for s = 1:count]
        U, By, Bz = y[(4count+1):end]
        current = [0, -im * K * Bz, im * K * By]
        flow = sum(ions[s].rho * gather .* velocity[s] for s = 1:count)
        u = (flow .- current) ./ n
        drag = map(1:count) do s
            rates === nothing && return zeros(ComplexF64, 3)
            return drag_vector(rates[s], mass, direction, u .- gather .* velocity[s])
        end
        load = -n .* curl_product(u, B0)
        load[1] -= im * D * (gamma - 1) * U
        for s = 1:count
            ion = ions[s]
            accelerated = gather .* curl_product(velocity[s], B0) .+ gather^2 .* drag[s]
            load .-= ion.rho .* drag[s] .+ mass * ion.rho * ion.q / ion.M .* accelerated
        end
        E = load ./ inertia
        out = zero(y)
        for s = 1:count
            force = gather .* (E .+ drag[s]) .+ curl_product(velocity[s], B0)
            out[4s-3] = velocity[s][1]
            out[(4s-2):(4s)] .= ions[s].q / ions[s].M .* force
        end
        axial = sum(ions[s].rho * velocity[s][1] for s = 1:count)
        density = -im * K * flux * sum(ions[s].rho * y[4s-3] for s = 1:count)
        temperature = ((gamma - 1) * U - pressure / n * density) / n
        out[4count+1] =
            -im * K * flux * internal / n * axial - im * D * gather * pressure / n * axial -
            conductivity * K^2 * temperature
        out[4count+2] = im * K * E[3]
        out[4count+3] = -im * K * E[2]
        return out
    end
    identity = Matrix{ComplexF64}(I, 4count + 3, 4count + 3)
    return reduce(hcat, [rate(identity[:, j]) for j in axes(identity, 2)])
end

function taylor(A, h)
    Z = h * A
    return I + Z * (I + Z / 2 * (I + Z / 3 * (I + Z / 4)))
end

wave(a, x) = real(a * cis(WAVENUMBER * x))
project(values, x) =
    2 * sum(v * cis(-WAVENUMBER * z) for (v, z) in zip(values, x)) / (length(x) * EPSILON)

function run_mode(shape, N; boost = 0.0, closures...)
    dx = LENGTH / N
    nodes = [(i - 1) * dx for i = 1:N]
    edges = nodes .+ dx / 2
    sites = shape isa TSC ? nodes : edges
    species = map(1:2) do s
        ion = IONS[s]
        ps = ParticleSet{1,Float64}(N; q = ion.q, m = ion.M)
        ps.weight .= ion.rho * dx / ion.q
        ps.x[1] .= mod.(sites .+ EPSILON .* wave.(AMPLITUDE[4s-3], sites), LENGTH)
        for c = 1:3
            ps.v[c] .= EPSILON .* wave.(AMPLITUDE[4s-3+c], sites)
        end
        ps.v[1] .+= boost
        return ps
    end
    model = QuasineutralInertialHybrid(
        YeeGrid((N,), (LENGTH,); boundaries = (:periodic,)),
        species;
        electron_mass = MASS,
        shape,
        guide_field = FIELD[1],
        adiabatic_index = GAMMA,
        magnetic = (
            FIELD[2] .+ EPSILON .* wave.(AMPLITUDE[10], edges),
            FIELD[3] .+ EPSILON .* wave.(AMPLITUDE[11], edges),
        ),
        internal_energy = INTERNAL .+ EPSILON .* wave.(AMPLITUDE[9], nodes),
        closures...,
    )
    for _ = 1:STEPS
        step!(model, DURATION / STEPS)
    end
    state = quasineutral_inertial_state(model)
    result = ComplexF64[]
    for ps in state.particles
        # Label each marker by its starting site, the Lagrangian coordinate.
        travel = ps.x[1] .- sites .- boost * DURATION
        push!(result, project(mod.(travel .+ LENGTH / 2, LENGTH) .- LENGTH / 2, sites))
        for c = 1:3
            push!(result, project(ps.v[c] .- (c == 1 ? boost : 0.0), sites))
        end
    end
    push!(result, project(state.internal_energy .- INTERNAL, nodes))
    push!(result, project(state.magnetic[1] .- FIELD[2], edges))
    push!(result, project(state.magnetic[2] .- FIELD[3], edges))
    return result
end

const CONTROLS = (
    no_inertia = (mass = 2.0^-30, rates = map(r -> map(v -> v * MASS * 2.0^30, r), RATES)),
    reversed_field = (field = map(-, FIELD),),
    no_drag = (rates = nothing,),
    swapped_drag = (
        rates = map(r -> (parallel = r.perpendicular, perpendicular = r.parallel), RATES),
    ),
    no_conduction = (conductivity = 0.0,),
    wrong_gamma = (gamma = 1.4,),
)

# Warm, resistive, conducting two-ion mode in an oblique field.
function dispersion(shape, sizes)
    closures = (collision_rates = RATES, electron_conductivity = CONDUCTIVITY)
    exact = exp(DURATION * symbol(nothing, WAVENUMBER, 1.0)) * AMPLITUDE
    scale = maximum(abs, exact)
    miss(a, b) = maximum(abs, a .- b) / scale
    coarse = NaN
    for N in sizes
        dx = LENGTH / N
        measured = run_mode(shape, N; closures...)
        h = DURATION / STEPS
        discrete = taylor(symbol(shape, WAVENUMBER, dx), h)^STEPS * AMPLITUDE
        agreement, error = miss(measured, discrete), miss(measured, exact)
        order = log2(coarse / error)
        controls = map(CONTROLS) do change
            miss(measured, taylor(symbol(shape, WAVENUMBER, dx; change...), h)^STEPS * AMPLITUDE)
        end
        println((; mode = nameof(typeof(shape)), N, measured, agreement, error, order, controls))
        @assert agreement < LINEAR_FACTOR * EPSILON^2
        @assert minimum(controls) > CONTROL_MISS
        isnan(coarse) || @assert abs(order - 2) < ORDER_BAND
        N == 32 && @assert error < MODE_LIMIT
        coarse = error
    end
    return nothing
end

# The model has no displacement current, so it is Galilean invariant. A moving
# plasma must carry the rest-frame mode with the field phase exp(-i k u0 t).
# This run exercises the electron momentum flux and the thermal advection,
# which vanish to first order at rest. CIC is excluded: its edge flux jumps
# when a cold lattice crosses a node, so RK4 cannot sample that crossing.
function boosted(shape)
    boost = 0.5
    rest = exp(DURATION * symbol(nothing, WAVENUMBER, 1.0; rates = nothing, conductivity = 0.0))
    exact = rest * AMPLITUDE
    unmoved = copy(exact)
    exact[9:11] .*= cis(-WAVENUMBER * boost * DURATION)
    scale = maximum(abs, exact)
    coarse = NaN
    for N in (8, 16, 32)
        measured = run_mode(shape, N; boost)
        error = maximum(abs, measured .- exact) / scale
        control = maximum(abs, measured .- unmoved) / scale
        order = log2(coarse / error)
        println((; boosted = nameof(typeof(shape)), N, measured, error, order, control))
        @assert control > CONTROL_MISS
        isnan(coarse) || @assert abs(order - 2) < ORDER_BAND
        N == 32 && @assert error < MODE_LIMIT
        coarse = error
    end
    return nothing
end

# Gauss-Legendre rule on [0, t] from the Jacobi matrix of the polynomials.
function gauss(t; count = 40)
    jacobi = SymTridiagonal(zeros(count), [j / sqrt(4.0 * j^2 - 1) for j = 1:(count-1)])
    rule = eigen(jacobi)
    return t .* (rule.values .+ 1) ./ 2, t .* abs2.(rule.vectors[1, :])
end

# Uniform drifting ions in an oblique field: J = 0 and u = sum rho_s V_s / n.
# Evenly spaced CIC markers keep the density uniform while they move, so the
# ODE for V_s is exact and the only error is RK4, of order 4. With relaxation
# rates below one, RK4 at h = 1/16 errs by less than h^4/120 = 1.3e-7, so
# DRIFT_LIMIT holds for every velocity and time-integrated receipt.
const DRIFT_LIMIT = 1e-6
function uniform_drift()
    ions = ((q = 1.0, M = 1.0, rho = 0.5), (q = 2.0, M = 3.0, rho = 0.5))
    # With equal charge densities only the summed rates act, so their parallel
    # and perpendicular sums must differ for the projector to be visible.
    rates = ((parallel = 1.5, perpendicular = 4.0), (parallel = 0.5, perpendicular = 3.0))
    field = (0.6, 0.5, -0.4)
    mass, internal = 0.125, 0.05
    opening = [0.9, 0.2, -0.1, -0.5, -0.3, 0.4]
    rho = [ion.rho for ion in ions]
    direction = normalize(collect(field))
    rows = [2, 3, 4, 6, 7, 8]
    function solve(chosen)
        options = (; ions, mass, field, internal, rates = chosen, conductivity = 0.0)
        A = real.(symbol(nothing, 0.0, 1.0; options...)[rows, rows])
        at(t) = reshape(exp(t * A) * opening, 3, 2)
        kinetic(v) =
            sum(ions[s].M / ions[s].q * rho[s] * sum(abs2, v[:, s]) / 2 for s = 1:2) +
            mass * sum(abs2, v * rho) / 2
        initial = kinetic(at(0.0))
        heat = ion_work = entropy = 0.0
        impulse = zeros(3)
        for (t, weight) in zip(gauss(1.0)...)
            v = at(t)
            u = v * rho
            power = 0.0
            for s = 1:2
                G = drag_vector(chosen[s], mass, direction, u .- v[:, s])
                power += rho[s] * sum((u .- v[:, s]) .* G)
                ion_work += weight * rho[s] * sum(v[:, s] .* G)
                impulse .+= weight * rho[s] .* G
            end
            heat += weight * power
            # U grows by the kinetic loss and dS = power/T dt with T = (gamma-1) U.
            entropy += weight * power / ((GAMMA - 1) * (internal + initial - kinetic(at(t))))
        end
        @assert abs(heat - initial + kinetic(at(1.0))) < 1e-13
        receipts = (; heat, ion_work, electron_work = -heat - ion_work, impulse, entropy)
        return (; velocity = vec(at(1.0)), receipts)
    end
    target = solve(rates)
    swapped = solve(map(r -> (parallel = r.perpendicular, perpendicular = r.parallel), rates))
    control = maximum(abs, swapped.velocity .- target.velocity)
    println((; drift = target, control))
    @assert control > 1000 * DRIFT_LIMIT
    # The exchange must do work of both signs for a signed test.
    @assert target.receipts.ion_work < 0 < target.receipts.electron_work

    N = 4
    coarse = NaN
    for steps in (4, 8, 16)
        species = map(1:2) do s
            ps = ParticleSet{1,Float64}(N; q = ions[s].q, m = ions[s].M)
            ps.x[1] .= ((1:N) .- 0.5) ./ N
            ps.weight .= ions[s].rho / (N * ions[s].q)
            for c = 1:3
                ps.v[c] .= opening[3*(s-1)+c]
            end
            return ps
        end
        model = QuasineutralInertialHybrid(
            YeeGrid((N,), (1.0,); boundaries = (:periodic,)),
            species;
            electron_mass = mass,
            guide_field = field[1],
            adiabatic_index = GAMMA,
            collision_rates = rates,
            magnetic = (fill(field[2], N), fill(field[3], N)),
            internal_energy = fill(internal, N),
        )
        for _ = 1:steps
            step!(model, 1 / steps)
        end
        state = quasineutral_inertial_state(model)
        velocity = [ps.v[c][1] for ps in state.particles for c = 1:3]
        spread = maximum(maximum(v) - minimum(v) for ps in state.particles for v in ps.v)
        @assert spread < 1e-14
        @assert maximum(abs, state.density .- 1) < 1e-14
        work = state.tensor_drag.cumulative
        @assert iszero(work.electron_work + work.ion_work + state.cumulative_joule_heating)
        change = state.cumulative_energy_change
        measured = (
            heat = Float64(state.cumulative_joule_heating),
            ion_work = Float64(work.ion_work),
            electron_work = Float64(work.electron_work),
            impulse = collect(Float64, work.ion_impulse),
            entropy = sum(log(e / internal) for e in state.internal_energy) / (N * (GAMMA - 1)),
        )
        error = maximum(abs, velocity .- target.velocity)
        receipts = map((a, b) -> maximum(abs, a .- b), measured, target.receipts)
        kinetic_loss = Float64(change.ion + change.electron_bulk)
        order = log2(coarse / error)
        println((; steps, velocity, measured, error, receipts, kinetic_loss, order))
        if steps == 16
            @assert error < DRIFT_LIMIT && maximum(receipts) < DRIFT_LIMIT
            @assert abs(kinetic_loss + target.receipts.heat) < DRIFT_LIMIT
        end
        isnan(coarse) || @assert abs(order - 4) < ORDER_BAND
        coarse = error
    end
    return nothing
end

# Conduction alone: ions of mass 2^40 stay put at n = 1, so T = p obeys
#   T' = (gamma-1) K T'',  T = 1 + a cos(kx) exp(-K k^2 t) at gamma = 2, and
#   S' = K int (T'/T)^2 dx = K k^2 L [1/sqrt(1 - a(t)^2) - 1].
# A uniform transverse field lowers K below its parallel value. Second-order
# differences and dt proportional to dx^2 give order 2. The leading constant
# is (k dx)^2/12 times an O(1) exponent, so HEAT_LIMIT is (k dx)^2/8 at N = 32.
const HEAT_LIMIT = 0.005
function conductive_entropy(By)
    amplitude, duration = 0.4, 1 / 64
    spec = (parallel = 0.5, perpendicular = 0.1, magnetic_scale = 0.5)
    Bx, k = 0.6, 2pi
    normal = spec.magnetic_scale^2 + Bx^2
    K = spec.perpendicular + (spec.parallel - spec.perpendicular) * normal / (normal + By^2)
    remaining(t, rate) = amplitude * exp(-rate * k^2 * t)
    function produced(rate)
        t, weights = gauss(duration)
        return rate * k^2 * sum(@. weights * (1 / sqrt(1 - remaining(t, rate)^2) - 1))
    end
    coarse = nothing
    for N in (8, 16, 32)
        nodes = [(i - 1) / N for i = 1:N]
        ps = ParticleSet{1,Float64}(N; q = 1, m = 2.0^40)
        ps.x[1] .= nodes .+ 1 / (2N)
        ps.weight .= 1 / N
        opening = 1 .+ amplitude .* cospi.(2 .* nodes)
        model = QuasineutralInertialHybrid(
            YeeGrid((N,), (1.0,); boundaries = (:periodic,)),
            [ps];
            electron_mass = 1.0,
            guide_field = Bx,
            adiabatic_index = 2.0,
            electron_conductivity = spec,
            magnetic = (fill(By, N), zeros(N)),
            internal_energy = opening,
        )
        # dt = 1/(2N^2) is half the stage bound for the parallel coefficient.
        for _ = 1:(N^2÷32)
            step!(model, 1 / (2N^2))
        end
        state = quasineutral_inertial_state(model)
        @assert state.time == duration
        final = 1 .+ remaining(duration, K) .* cospi.(2 .* nodes)
        receipt = Float64(state.conduction.cumulative_entropy_production)
        stored = sum(log.(state.internal_energy ./ opening)) / N
        error = (
            temperature = maximum(abs, state.internal_energy .- final) / amplitude,
            receipt = abs(receipt / produced(K) - 1),
            stored = abs(stored / produced(K) - 1),
        )
        control = abs(receipt / produced(spec.parallel) - 1)
        order = coarse === nothing ? nothing : map((a, b) -> log2(a / b), coarse, error)
        println((; By, N, K, receipt, stored, exact = produced(K), error, order, control))
        # RK4 resolves one step of the stiffest mode to better than 1e-4.
        @assert abs(stored / receipt - 1) < 1e-4
        order === nothing || @assert all(p -> abs(p - 2) < ORDER_BAND, order)
        # Ignoring the transverse field would overstate the production.
        iszero(By) || @assert control > 10 * HEAT_LIMIT
        coarse = error
    end
    @assert maximum(coarse) < HEAT_LIMIT
    return nothing
end

function main()
    println((; julia = VERSION, epsilon = EPSILON, steps = STEPS))
    uniform_drift()
    conductive_entropy(0.0)
    conductive_entropy(0.8)
    dispersion(CIC(), (8, 16, 32))
    dispersion(TSC(), (8, 16))
    dispersion(PCS(), (8, 16))
    boosted(TSC())
    boosted(PCS())
    return nothing
end

main()
end
