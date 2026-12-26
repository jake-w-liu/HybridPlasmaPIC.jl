# julia --startup-file=no --threads=1 --project=. benchmark/yee_transport_reference.jl
module YeeTransportReference
using HybridPlasmaPIC

# A cold plasma with two mobile ion populations. One marker of each kind
# is centered on every node. Each triangular cloud has half-width dx.
# Its overlap with the adjacent edge cells is (1/2,1/2), and with the
# three linear node functions it is (1,4,1)/6 by integrating the hats.
# The same factors enter the electric gather and current deposit.
const IONS = ((q = 1.0, m = 1.0, rho = 0.5), (q = 2.0, m = 4.0, rho = 0.5))
const LENGTH, LIGHT, MASS = 8.0, 2.0, 0.25
const DURATION, AMPLITUDE = 0.5, -2.0^-20
const WAVENUMBER = 2pi / LENGTH
# Neglected nonlinear accelerations are quadratic in amplitude. Compare
# the normalized wave to eight amplitudes, and each faulty electric wave
# to ten such bounds. Centered differences and kicks are second order.
# On the finest mesh k*dx = 2pi/64 and the largest h*omega is below 3/64.
const LINEAR_LIMIT = 8abs(AMPLITUDE)
const ORDER_BAND = 0.12

function ions(n, law)
    ps = ParticleSet{1,Float64}(n; q = law.q, m = law.m)
    dx = LENGTH / n
    ps.x[1] .= (0:(n-1)) .* dx
    fill!(ps.weight, dx * law.rho / law.q)
    return ps
end

function cold_wave(n, transverse)
    model = YeeColdElectronFluid(
        YeeGrid((n,), (LENGTH,); boundaries = (:periodic,));
        ion_charge = zeros(n),
        electron_mass = MASS,
        c = LIGHT,
        mobile_ions = [ions(n, law) for law in IONS],
        ion_shape = YeeTriangularCloud(LENGTH / n),
    )
    if transverse
        fill!(model.density, 1.0)
        model.fields.E[2] .= [AMPLITUDE * cospi(2j / n) for j = 0:(n-1)]
    else
        # Gauss gives E = amplitude*cos(k*x) on the edges. Pair exactly
        # representable density increments over opposite half periods so
        # that electron charge cancels the cloud charge before rounding E.
        K = 2sinpi(1 / n) * n / LENGTH
        delta = [round(2.0^50 * AMPLITUDE * K * sinpi(2j / n)) / 2.0^50 for j = 0:(n÷2-1)]
        model.density .= 1 .+ [delta; -delta]
    end
    return init!(model)
end

# With E initially a cosine and both velocities and B zero, the centered
# oscillator has E_j = cos(j theta) and 2 sin(theta/2) = omega h. Each
# endpoint velocity is proportional to the trapezoidal integral of E.
# The current of each species takes its fraction of omega^2 of the loss
# in electric energy. The spatial mean of cos^2/2 is 1/4.
function wave_solution(transverse, dx, h; mobile = 1, mass = MASS, clouds = true)
    kdx = WAVENUMBER * dx
    K = transverse ? WAVENUMBER * sinc(dx / LENGTH) : 0.0
    e = transverse ? 1.0 : cos(kdx / 2)
    b = !clouds ? 1.0 : transverse ? (2 + cos(kdx)) / 3 : e
    electron = e^2 / mass
    ion = mobile * b^2 * sum(s -> s.rho * s.q / s.m, IONS)
    omega = sqrt((LIGHT * K)^2 + electron + ion)
    half = asin(omega * h / 2)
    phase = iszero(h) ? omega * DURATION : 2half * DURATION / h
    integral = sin(phase) * cos(half) / omega
    work = (sin(phase) / omega)^2 / 4
    return (
        electric = cos(phase),
        magnetic = K * integral,
        momentum = -e * integral,
        velocities = map(s -> b * s.q / s.m * integral, IONS),
        ion_energy = ion * integral^2 / 4,
        ion_work = ion * work,
        electron_work = electron * work,
    )
end

function wave(n, steps, transverse, refine_time)
    h, dx = DURATION / steps, LENGTH / n
    model = cold_wave(n, transverse)
    for _ = 1:steps
        step!(model, h)
    end
    report = yee_cold_electron_diagnostics(model)
    particles = yee_fluid_ions(model)
    axis = transverse ? 2 : 1
    # A negative initial longitudinal E takes the first ion across the seam.
    transverse || @assert all(ps -> ps.x[1][1] > LENGTH - dx, particles)
    @assert report.gauss_error < 8steps * eps(Float64)
    nodes = [cospi(2j / n) for j = 0:(n-1)]
    edge_E = [cospi((2j + 1) / n) for j = 0:(n-1)]
    edge_B = [sinpi((2j + 1) / n) for j = 0:(n-1)]
    profile = transverse ? nodes : edge_E
    miss(field, amplitude, shape) = maximum(abs, field ./ AMPLITUDE .- amplitude .* shape)
    electric_error(sol) = miss(model.fields.E[axis], sol.electric, profile)
    energy(amount) = Float64(amount) / (LENGTH * AMPLITUDE^2)
    function discrepancy(sol)
        ion = maximum(eachindex(particles)) do i
            miss(particles[i].v[axis], sol.velocities[i], nodes)
        end
        return max(
            electric_error(sol),
            miss(model.fields.B[3], sol.magnetic, edge_B),
            miss(model.momentum[axis], sol.momentum, nodes),
            ion,
            abs(energy(report.ion_kinetic_energy) - sol.ion_energy),
            abs(energy(report.ion_cumulative.lorentz_work) - sol.ion_energy),
            abs(energy(report.ion_cumulative.ion_current_work) - sol.ion_work),
            abs(energy(report.ion_cumulative.electron_current_work) - sol.electron_work),
        )
    end
    reference(; changes...) = wave_solution(transverse, dx, h; changes...)
    controls = (
        fixed = electric_error(reference(; mobile = 0)),
        wrong_sign = electric_error(reference(; mobile = -1)),
        point_ions = electric_error(reference(; clouds = false)),
        heavier = electric_error(reference(; mass = 1.1MASS)),
    )
    agreement = discrepancy(reference())
    # At fixed mesh compare to the exact time solution of the spatial
    # discretization. When both spacings shrink, compare to the continuum.
    error = discrepancy(wave_solution(transverse, refine_time ? dx : 0.0, 0.0))
    println((; transverse, refine_time, n, steps, agreement, controls, error))
    @assert agreement < LINEAR_LIMIT
    @assert minimum(controls) > 10LINEAR_LIMIT
    return error
end

function waves()
    for transverse in (false, true), refine_time in (false, true)
        coarse = nothing
        for steps in (8, 16, 32)
            fine = wave(refine_time ? 16 : 2steps, steps, transverse, refine_time)
            if coarse !== nothing
                order = log2(coarse / fine)
                println((; order))
                @assert abs(order - 2) < ORDER_BAND
            end
            coarse = fine
        end
        @assert coarse < (refine_time ? 3 / 64 : 2pi / 64)^2 / 4
    end
end

# The uniform field is parallel to b = (0,1,1)/sqrt(2). For
# P = I + (p(x)-1) b b' the longitudinal pressure column is constant
# and the magnetic kicks leave P unchanged. Thus the fluid stays at rest,
# Rusanov diffusion at speed sqrt(3/m) acts on p alone, and heat follows
# F = -(2/3) kappa_xx p'. The Frobenius norm of b b' is one. Counting
# its off-diagonal entry only once would give the wrong saturation.
const HEAT = (parallel = 1 / 4, perpendicular = 1 / 16, magnetic_scale = 1 / 2)
const REFERENCE = 1.5
# Bx = 0, By = Bz = 1/2. Magnetic regularization gives one third of the contrast.
const MOBILITY = HEAT.perpendicular + (HEAT.parallel - HEAT.perpendicular) / 3
const FLUX_SCALE = 2pi * MOBILITY / 3
pressure(x) = 1 + cospi(2x) / 2
# Keep the input and the Rusanov output exactly gyrotropic in binary64.
# The half difference (p-1)/2 uses 39 fractional bits. Diffusion in the
# first row multiplies it by 1/(32n), at most 12 more bits at n = 128.
opening(n) = [1 + round(2.0^38 * (pressure(j / n) - 1)) / 2.0^38 for j = 0:(n-1)]
slope(x) = -pi * sinpi(2x)
growth(p, spitzer) = spitzer ? ((2 + p) / (3REFERENCE))^2.5 : 1.0

function flux(p, gradient, spitzer, cap; mobility = MOBILITY)
    classical = -2 / 3 * mobility * growth(p, spitzer) * gradient
    limit = 2cap / sqrt(3)
    return clamp(classical, -limit, limit)
end

function hot_wave(n, spitzer, cap)
    conductivity = spitzer ? (; HEAT..., reference_temperature = REFERENCE) : HEAT
    model = YeeColdElectronFluid(
        YeeGrid((n,), (1.0,); boundaries = (:periodic,));
        ion_charge = ones(n),
        electron_mass = 3 / 4,
        ten_moment = true,
        electron_conductivity = conductivity,
        electron_heat_flux_cap = isfinite(cap) ? cap : nothing,
    )
    fill!(model.density, 1.0)
    foreach(B -> fill!(B, 0.5), model.fields.B[2:3])
    P = yee_electron_pressure_tensor(model)
    fill!(P[1], 1.0)
    P[6] .= (opening(n) .- 1) ./ 2
    P[2] .= 1 .+ P[6]
    P[3] .= P[2]
    return init!(model)
end

# S = int log(det(P))/2 = int log(p)/2. Its source is int F (1/p)'/2.
# Integrate a full period on two meshes and require their disagreement to
# be much smaller than the smallest accepted entropy error.
function production(spitzer, cap, samples)
    total = sum(0:(samples-1)) do j
        p, derivative = pressure(j / samples), slope(j / samples)
        -flux(p, derivative, spitzer, cap) * derivative / (2p^2)
    end
    return total / samples
end

function heat(n, spitzer, cap, production_rate)
    model = hot_wave(n, spitzer, cap)
    h = 1 / (32n^2)
    step!(model, h)
    report = yee_cold_electron_diagnostics(model)
    @assert iszero(report.kinetic_energy) && all(isone, model.density)
    @assert abs(report.cumulative.internal_change) < 8eps(Float64)
    transfer = report.conduction.last_face_pressure_transfer
    @assert all(c -> all(iszero, transfer[c]), (1, 4, 5))
    @assert transfer[2] == transfer[3] == transfer[6] == report.conduction.last_face_energy
    # Each half-trace is half the parallel transfer. Check the cap in
    # exact arithmetic before converting to a floating flux for comparison.
    if isfinite(cap)
        @assert 3 * maximum(abs2, transfer[6]) <= Rational{BigInt}(h * cap)^2
    end
    measured = 2 .* Float64.(transfer[6]) ./ h
    p = opening(n)
    # Rusanov speed is two. With zero velocity the other raw moments are constant.
    before = p .+ h * n .* (circshift(p, 1) .- 2 .* p .+ circshift(p, -1))
    right = circshift(before, -1)
    expected = flux.((before .+ right) ./ 2, n .* (right .- before), spitzer, cap)
    after = before .+ h * n .* (circshift(expected, 1) .- expected)
    P = yee_electron_pressure_tensor(model)
    stored = P[2] .+ P[6]
    # The differences of two unit-scale pressures amplify rounding by n.
    @assert maximum(abs, measured .- expected) < 8n * eps(Float64)
    @assert maximum(abs, stored .- after) < 8eps(Float64)
    @assert all(isone, P[1]) && P[2] == P[3]
    # Rounding the heat row can leave a one-ulp difference of the
    # perpendicular pressures. Only its rotation can generate xy and xz.
    @assert max(maximum(abs, P[4]), maximum(abs, P[5])) < 2h * eps(Float64)
    @assert maximum(abs, P[2] .- P[6] .- 1) < 8eps(Float64)
    @assert sum(log, stored) > sum(log, before)
    entropy = sum(measured .* (inv.(right) .- inv.(before))) / 2
    edges = [(j - 0.5) / n for j = 1:n]
    reference(limit; mobility = MOBILITY, law = spitzer) =
        flux.(pressure.(edges), slope.(edges), law, limit; mobility)
    miss(target) = maximum(abs, measured .- target) / FLUX_SCALE
    error = (flux = miss(reference(cap)), entropy = abs(entropy / production_rate - 1))
    controls = (unprojected = miss(reference(cap; mobility = HEAT.parallel)),)
    if isfinite(cap)
        missing_cross = miss(reference(cap * sqrt(4 / 3)))
        controls = (; controls..., missing_cross, uncapped = miss(reference(Inf)))
    end
    spitzer && (controls = (; controls..., constant = miss(reference(cap; law = false))))
    println((; n, spitzer, cap, entropy, error, controls))
    # A centered difference of this cosine misses by pi^2/(6n^2) of
    # its peak. Centered temperature and the 5/2 power add at most
    # 2.5*pi^2/(4n^2*2.5); the prior Rusanov row contributes O(n^-3).
    # Clipping is nonexpansive. The entropy integral also includes a
    # reciprocal pair, p >= 1/2, and corners where the cap switches.
    @assert error.flux < 6 / n^2
    @assert error.entropy < 40 / n^2
    @assert minimum(controls) > 1 / 64
    return error
end

function tensor_heat()
    for spitzer in (false, true), capped in (false, true)
        # Activate the cap on only part of the period with either law.
        cap = capped ? (spitzer ? 1 / 32 : 1 / 8) : Inf
        rate = production(spitzer, cap, 2^17)
        @assert abs(production(spitzer, cap, 2^16) / rate - 1) < 1e-8
        coarse = nothing
        for n in (32, 64, 128)
            fine = heat(n, spitzer, cap, rate)
            # Only the unlimited profiles are smooth at every face.
            if coarse !== nothing && !capped
                order = map((a, b) -> log2(a / b), coarse, fine)
                println((; order))
                @assert all(p -> abs(p - 2) < ORDER_BAND, order)
            end
            coarse = fine
        end
    end
end

println((; julia = VERSION, threads = Threads.nthreads(), amplitude = AMPLITUDE))
waves()
tensor_heat()
end
