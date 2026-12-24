# How protons, He++ and electrons in a uniform plasma reach one temperature and one velocity,
# computed without the simulated model.

# The densities, charges and masses of the ions. Their charge density is one, and so is the
# density of the electrons.
const _RELAX_IONS = (; n = (0.8, 0.1), q = (1, 2), m = (1, 4))

"""
    _relaxed_temperatures(setting, times; cells, scale)

Solve the Landau equation of the ions for the given `times`, which start at zero and are equally
spaced. Ions without a mean velocity keep isotropic distributions f(v), for which

    ∂f/∂t = -(1/v²) ∂(v² J)/∂v,
    J = -Σ_b 2C (q q_b/m)² (m/m_b N_b/v² f + (E_b/v³ + I_b)/3 ∂f/∂v) - ν (v f + T_e/m ∂f/∂v).

N and E are the integrals of 4πu²f and 4πu⁴f up to v, and I is that of 4πuf beyond v. The
constant C is log(Λ)/(8πε₀²). The last term comes from the light electrons, which stay Maxwellian.
Return the temperatures, the ratios of the fourth moment to that of a Maxwellian, and the electron
temperature. `scale` multiplies all rates.
"""
function _relaxed_temperatures(setting, times; cells = 400, scale = 1.0)
    (; n, q, m) = _RELAX_IONS
    (; temperatures, electron_temperature, electron_mass, logarithm, epsilon0) = setting
    C = scale * logarithm / (8π * epsilon0^2)
    # Beyond this speed even the hottest possible protons have a density below exp(-20).
    faces = range(0, sqrt(40 * maximum(temperatures)); length = cells + 1)
    inner, width = faces[2:end-1], step(faces)
    centres = faces[1:end-1] .+ width / 2
    shell(p) = 4π / (p + 1) .* diff(faces .^ (p + 1))
    volume, square, fourth, inverse = shell(2), shell(4), shell(6), shell(1)
    f = map(n, m, temperatures) do density, mass, T
        maxwellian = exp.(-mass .* centres .^ 2 ./ 2T)
        maxwellian .* (density / sum(maxwellian .* volume))
    end
    temperature(f, mass) = mass * sum(f .* square) / (3 * sum(f .* volume))
    shape(f) = 3 / 5 * sum(f .* fourth) * sum(f .* volume) / sum(f .* square)^2
    friction_rate(charge, mass, T, Te) =
        2sqrt(2π) / 3π * C * charge^2 / (mass * electron_mass * (Te / electron_mass + T / mass)^1.5)

    function rates(f, Te)
        targets = map(f) do target
            N, E = cumsum(target .* volume), cumsum(target .* square)
            I = sum(target .* inverse) .- cumsum(target .* inverse)
            (N[1:end-1], E[1:end-1], I[1:end-1])
        end
        changes = map(f, q, m) do own, charge, mass
            middle, slope = (own[1:end-1] .+ own[2:end]) ./ 2, diff(own) ./ width
            ν = friction_rate(charge, mass, temperature(own, mass), Te)
            flux = @. -ν * (inner * middle + Te / mass * slope)
            for ((N, E, I), other_charge, other_mass) in zip(targets, q, m)
                factor = 2C * (charge * other_charge / mass)^2
                @. flux -=
                    factor *
                    (mass / other_mass * N / inner^2 * middle + (E / inner^3 + I) / 3 * slope)
            end
            -diff([0; 4π .* inner .^ 2 .* flux; 0]) ./ volume
        end
        heat = sum(zip(f, q, m, n)) do (own, charge, mass, density)
            T = temperature(own, mass)
            3 * density * friction_rate(charge, mass, T, Te) * (Te - T)
        end
        return changes, -heat * 2 / 3
    end

    # The diffusion is largest for slow protons. Its explicit step is stable up to 0.7 width²/D.
    diffusion = sum(zip(f, q)) do (target, charge)
        2C * charge^2 * sum(target .* inverse) / 3
    end
    interval = Float64(step(times))
    substeps = ceil(Int, interval * diffusion / (0.3 * width^2))
    h, Te = interval / substeps, Float64(electron_temperature)
    row(f, Te) = (map(temperature, f, m)..., map(shape, f)..., Te)
    rows = [row(f, Te)]
    ahead(f, change, h) = map((a, b) -> a .+ h .* b, f, change)
    for _ in times[2:end]
        for _ = 1:substeps
            a, ea = rates(f, Te)
            b, eb = rates(ahead(f, a, h / 2), Te + h / 2 * ea)
            c, ec = rates(ahead(f, b, h / 2), Te + h / 2 * eb)
            d, ed = rates(ahead(f, c, h), Te + h * ec)
            f = map((f, a, b, c, d) -> @.(f + h / 6 * (a + 2b + 2c + d)), f, a, b, c, d)
            Te += h / 6 * (ea + 2eb + 2ec + ed)
        end
        push!(rows, row(f, Te))
    end
    names = (:proton_temperature, :helium_temperature, :proton_shape, :helium_shape)
    return NamedTuple{(names..., :electron_temperature)}(Tuple(eachrow(stack(rows))))
end

"""
    _relaxed_drifts(setting, times; scale)

Solve the equations of ions that drift along the magnetic field and collide with electrons only.
The electrons pull on each ion with the force -κq²(u - u_e), where κ = η₁/T_e^(3/2). Without a
current they follow the mean motion of the charges, and the electric field holds them there. The
friction heats the electrons, which share the heat with the ions at twice the rates κq²/m of the
friction.
"""
function _relaxed_drifts(setting, times; scale = 1.0, substeps = 400)
    n, q, m = map(collect, _RELAX_IONS)
    function rates(state)
        u, T, Te = state[1:2], state[3:4], state[5]
        κ = scale * setting.resistivity / Te^1.5
        slip = u .- sum(q .* n .* u)
        pull = κ .* q .^ 2 .* slip
        heat = 3κ .* q .^ 2 .* n ./ m .* (Te .- T)
        acceleration = (q .* sum(n .* pull) .- pull) ./ m
        return [acceleration; heat ./ (1.5 .* n); (sum(n .* pull .* slip) - sum(heat)) / 1.5]
    end
    state = Float64[setting.drifts..., setting.temperatures..., setting.electron_temperature]
    rows, h = [state], Float64(step(times)) / substeps
    for _ in times[2:end]
        for _ = 1:substeps
            a = rates(state)
            b = rates(state .+ h / 2 .* a)
            c = rates(state .+ h / 2 .* b)
            d = rates(state .+ h .* c)
            state = state .+ h / 6 .* (a .+ 2b .+ 2c .+ d)
        end
        push!(rows, state)
    end
    names = (:proton_drift, :helium_drift, :proton_temperature, :helium_temperature)
    return NamedTuple{(names..., :electron_temperature)}(Tuple(eachrow(stack(rows))))
end
