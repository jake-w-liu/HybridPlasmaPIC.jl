# Kinetic ions with massless fluid electrons: the hybrid stepper, also with an antenna, and CAM-CL.
using HybridPlasmaPIC, LinearAlgebra, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

# A circular wave exp(i*K*x) runs along a uniform field. With one ion of each population per
# cell the density is uniform, and all ions of a population move alike up to a rotation by
# K*x about the x axis. The first ion of each population and the amplitudes of the fields
# therefore describe the plasma, at any amplitude of the wave. A vector is written as its
# x component and the complex number F_y + i*F_z, so curl(F) = -K*F for a transverse wave.
const CELLS, LENGTH = 8, 4.0
const DX, K = LENGTH / CELLS, 2pi / LENGTH
const NODES = DX .* (0:CELLS-1)

# One of the alpha particles leaves the box and comes back on the other side.
const PROTONS = (; q = 1.0, m = 1.0, n = 0.6, x = 0.35, v = [0.4, 0.2, -0.1])
const ALPHAS = (; q = 2.0, m = 5.0, n = 0.3, x = 0.1, v = [-0.7, 0.1, 0.3])
const BOTH, THERMAL = [PROTONS, ALPHAS], IsothermalElectrons(0.2)

# The three components at all nodes, or at all ions relative to the first one.
function spread(along, across)
    turned = across .* cis.(K .* NODES)
    return fill(along, CELLS), real.(turned), imag.(turned)
end

const DRIVE = 0.3 - 0.1im # The amplitude of the electric field of the antenna.
driven(g, model, shape, N) = AntennaHybridStepper(g, model, spread(0.0, DRIVE); shape)
fields(st) = st isa AntennaHybridStepper ? st.inner.fields : st.fields

# In two dimensions the wave runs along y, and all vectors are turned so that x, y and z
# become y, z and x. This returns the components along the axes of the wave.
turned(F, D) = D == 1 ? F : (F[2], F[3], F[1])

physics(closure; options...) =
    (haskey(options, :resistivity) ? CoulombHybridModel : HybridModel)(closure; options...)

function plasma(build, closure, ions; D = 1, b = 0.5 + 0.2im, guide = 1.5, options...)
    g = D == 1 ? FourierGrid((CELLS,), (LENGTH,)) : FourierGrid((1, CELLS), (DX, LENGTH))
    st = build(g, physics(closure; options...), CIC(), 0)
    foreach(copyto!, turned(fields(st).B, D), spread(guide, b))
    fill!(fields(st).pe, 0.3)
    species = map(ions) do ion
        ps = ParticleSet{D,Float64}(CELLS; ion.q, ion.m)
        fill!(ps.weight, ion.n * prod(g.dx))
        fill!(ps.x[1], DX / 3)
        ps.x[D] .= mod.(ion.x .+ NODES, LENGTH)
        foreach(copyto!, turned(ps.v, D), spread(ion.v[1], complex(ion.v[2], ion.v[3])))
        return ps
    end
    particles = length(species) == 1 ? only(species) : species
    initialize!(st, particles)
    return st, particles
end

initialize!(st, ions) = st isa CAMCLStepper ? init_camcl!(st, ions) : init!(st, ions)

# A copy of some ions without weight.
function tracers(ions)
    copied = deepcopy(ions)
    fill!(copied.weight, 0)
    return copied
end

# The smallest number of field substeps is also the default.
take_step!(st, ions, h, NB) = NB == 1 ? step!(st, ions, h) : step!(st, ions, h; NB)
take_step!(st::CAMCLStepper, ions, h, NB) =
    NB == 2 ? step_camcl!(st, ions, h) : step_camcl!(st, ions, h; NB)

# Linear interpolation multiplies a wave by this factor, and deposition by its conjugate.
function shape(x)
    f = mod(x / DX, 1)
    return (1 - f) * cis(-K * f * DX) + f * cis(K * (1 - f) * DX)
end

function runge_kutta(rate, y, h)
    first = rate(y)
    second = rate(y + h / 2 * first)
    third = rate(y + h / 2 * second)
    return y + h / 6 * (first + 2second + 2third + rate(y + h * third))
end

# Two copies of the field, half a substep apart (Matthews 1994).
function cyclic_leapfrog((a, c), rate, h, NB)
    c += h / 2 * rate(a)
    for n = 1:NB
        a += h * rate(c)
        c += (n < NB ? h : h / 2) * rate(a)
    end
    return a, c
end

# The largest component of a transverse wave at the nodes.
peak(b) = maximum(x -> maximum(abs, reim(b * cis(K * x))), NODES)

# Follow the reduced plasma through steps (h, NB, factor). The field is multiplied by the
# factor before the step, and the antenna acts on it after the substeps. The electrons pull on
# each species with the force -kappa*q^2*n_s*(u_s - u_e), where kappa = eta*n^2/sum(q^2*n_s), and
# the species pull on the electrons with the opposite forces. The field -etaH*lap(J) pulls on each
# charge alike. Only transport electrons are heated. The parameter `resistivity` belongs to Coulomb
# collisions, for which eta = resistivity*Z/T^(3/2) with Z = sum(q^2*n_s)/n. The viscosity m of the
# electrons adds the field m*lap(u_e)/n, which also pushes the ions, and the heat m*|grad(u_e)|^2.
function follow(
    ions,
    steps;
    D = 1, # The number of dimensions changes nothing.
    cyclic = false,
    transport = false,
    drive = 0,
    tension = B -> 1,
    b = 0.5 + 0.2im,
    guide = 1.5,
    η = 0,
    resistivity = nothing,
    viscosity = 0,
    ηH = 0,
    de2 = 0,
    nfloor = 0,
)
    x, v, p = [ion.x for ion in ions], [ion.v for ion in ions], 0.3
    charge = sum(ion.q * ion.n for ion in ions)
    square = sum(ion.q^2 * ion.n for ion in ions)
    density = max(charge, nfloor)
    at((along, across), x) = [real(along); reim(shape(x) * across * cis(K * x))...]
    temperature(p) = transport ? real(p) / charge : THERMAL.Te
    ohmic(p) = resistivity === nothing ? η : resistivity * square / charge / sqrt(temperature(p)^3)
    # The mean velocity of each species.
    flow(x, v) = map((x, v) -> [v[1], conj(shape(x)) * complex(v[2], v[3]) * cis(-K * x)], x, v)
    current(us) = sum(ion.q * ion.n * u for (ion, u) in zip(ions, us))
    # The velocity of each species relative to the electrons, times the charge density.
    slips(us, b) = [charge * u - current(us) + [0, -K * b] for u in us]
    # The forces on a unit of charge that the friction exerts on each species.
    function friction(us, b, p)
        hyper = [0, -ηH * K^3 * b]
        return [
            ion.q * charge / square * ohmic(p) * s + hyper for (ion, s) in zip(ions, slips(us, b))
        ]
    end
    # E = -u x B + (J x B - F)/n and the friction. The tension 1 - (p_par - p_perp)/B^2 contains
    # the electron force F, which is zero for a scalar pressure.
    function electric(us, b, p)
        along, across = current(us) / density
        hall = im * guide * tension(hypot(guide, abs(b))) / density
        ideal = [-imag(conj(across) * b), im * (guide * across - along * b) + K * hall * b]
        drag = sum(ion.q * ion.n * R for (ion, R) in zip(ions, friction(us, b, p))) / charge
        ideal += [0, -viscosity * K^2 * (across + K * b / density) / density]
        return (ideal + drag) ./ [1, 1 + de2 * K^2]
    end
    function both(us, b, p)
        total = electric(us, b, p)
        return [total - R for R in friction(us, b, p)], total
    end
    # The work of the friction on the electrons.
    function heat(us, b, p)
        rubbed = sum(ion.n * ion.q^2 * sum(abs2, s) for (ion, s) in zip(ions, slips(us, b)))
        shear = K * (current(us)[2] + K * b) / density
        return ohmic(p) * rubbed / square + ηH * K^4 * abs2(b) + viscosity * abs2(shear)
    end
    force, E = both(flow(x, v), b, p)
    last = substep = 0.0
    copies = (b, b)
    return map(steps) do (h, NB, factor)
        factor == 1 || (substep = 0.0)
        b *= factor
        v = map(ions, x, v, force) do ion, x, v, force
            e, B, ratio = at(force, x), at((guide, b), x), ion.q / ion.m
            # The first step moves the velocity back by half a step.
            last == 0 && (v -= h / 2 * ratio * (e + v × B))
            # The new velocity w solves w = v + a*(e + (v + w)/2 x B).
            a = ratio * (last == 0 ? h : (last + h) / 2)
            C = a / 2 * [0 B[3] -B[2]; -B[3] 0 B[1]; B[2] -B[1] 0]
            (I - C) \ ((I + C) * v + a * e)
        end
        u = flow(x .+ h / 2 .* first.(v), v)
        rate(b, p) = K * electric(u, b, p)[2]
        if cyclic
            # A new substep or copies that differ by more than a tenth start from their mean.
            h / NB == substep || (copies = (b, b))
            copies = cyclic_leapfrog(copies, b -> rate(b, p), h / NB, NB)
            b = sum(copies) / 2
            near = peak(copies[1] - copies[2]) <= max(guide, peak(copies[1])) / 10
            substep = near ? h / NB : 0.0
        else
            heating(b, p) = transport ? 2 / 3 * heat(u, b, p) : 0
            for _ = 1:NB
                b, p = runge_kutta(y -> [rate(y...), heating(y...)], [b, p], h / NB)
            end
        end
        b += h * K * drive
        x = x .+ h .* first.(v)
        force, _ = both(flow(x, v), b, p)
        predicted = map(ions, x, v, force) do ion, x, v, force
            v + h / 2 * ion.q / ion.m * (at(force, x) + v × at((guide, b), x))
        end
        force, E = both(flow(x, predicted), b, p)
        last = h
        return (; x, v, b, E, p = real(p))
    end
end

close_to(values, expected) = all(isapprox.(values, expected; atol = 64eps()))

# CGL electrons with p_perp = 0.1*n*B and p_par = 0.3*n^3/B^2 at the density n = 1.2.
tension(B) = 1 - (0.3 * 1.2^3 / B^2 - 0.1 * 1.2 * B) / B^2

const LOSSES = (; η = 0.02, ηH = 0.003)
const HEAVY = (; LOSSES..., de2 = 0.1)
const COULOMB = (; resistivity = 0.005, ηH = 0.003)
const VISCOUS = (; COULOMB..., viscosity = 0.004)
const TENSOR, HEATED = CGLElectrons(0.1, 0.3, 1, 1), TransportElectrons(5 / 3)
const CASES = (
    isothermal = (HybridStepper, THERMAL, BOTH, HEAVY, (;)),
    isothermal_2D = (HybridStepper, THERMAL, BOTH, (; HEAVY..., D = 2), (;)),
    floor = (HybridStepper, THERMAL, [PROTONS], (; nfloor = 2), (;)),
    CGL = (HybridStepper, TENSOR, BOTH, HEAVY, (; tension)),
    antenna = (driven, HEATED, BOTH, LOSSES, (; transport = true, drive = DRIVE)),
    coulomb = (HybridStepper, THERMAL, BOTH, (; VISCOUS..., de2 = 0.1), (;)),
    coulomb_protons = (HybridStepper, HEATED, [PROTONS], VISCOUS, (; transport = true)),
    coulomb_antenna = (driven, HEATED, BOTH, COULOMB, (; transport = true, drive = DRIVE)),
    CAMCL_coulomb = (CAMCLStepper, THERMAL, [PROTONS], VISCOUS, (; cyclic = true)),
    CAMCL = (CAMCLStepper, THERMAL, BOTH, HEAVY, (; cyclic = true)),
    CAMCL_2D = (CAMCLStepper, THERMAL, BOTH, (; HEAVY..., D = 2), (; cyclic = true)),
    CAMCL_floor = (CAMCLStepper, THERMAL, [PROTONS], (; nfloor = 2), (; cyclic = true)),
    # The fast decay of this field drives the copies of CAM-CL apart by 19 percent. The friction
    # between two species would need much shorter steps.
    CAMCL_decay = (
        CAMCLStepper,
        THERMAL,
        [PROTONS],
        (; guide = 0, η = 72, de2 = 4),
        (; cyclic = true),
    ),
)

@testset "A wave of any amplitude obeys its reduced equations, $name" for name in keys(CASES)
    build, closure, ions, options, known = CASES[name]
    st, particles = plasma(build, closure, ions; options...)
    guide, least, D = get(options, :guide, 1.5), build === CAMCLStepper ? 2 : 1, get(options, :D, 1)
    B, E = map(F -> vec.(turned(F, D)), (fields(st).B, fields(st).E))
    steps = [(1 / 16, 2, 1), (1 / 16, 2, 1), (1 / 16, 2, 1.25), (1 / 32, 3, 1), (1 / 32, least, 1)]
    for ((h, NB, factor), wave) in zip(steps, follow(ions, steps; options..., known...))
        if factor != 1
            foreach(b -> b .*= factor, B[2:3])
            # A species without ions changes nothing. Neither do ions without weight, although
            # they need larger workspaces.
            particles isa Vector &&
                push!(particles, ParticleSet{D,Float64}(0), tracers(first(particles)))
        end
        take_step!(st, particles, h, NB)
        @test close_to(B, spread(guide, wave.b))
        @test close_to(E, spread(wave.E...))
        for (ps, x, v) in zip(H._pressure_populations(particles), wave.x, wave.v)
            @test close_to(turned(ps.v, D), spread(v[1], complex(v[2], v[3])))
            @test all(x -> 0 <= x < LENGTH, ps.x[D])
            shift = rem.(ps.x[D] .- x .- NODES, LENGTH, RoundNearest)
            @test maximum(abs, shift) <= 64eps()
        end
        closure === HEATED && @test close_to(fields(st).pe, wave.p)
    end
    clock = st isa AntennaHybridStepper ? st.inner : st
    @test (clock.time[], clock.step[], clock.last_dt[]) == (1 / 4, 5, 1 / 32)
end

# The friction between electrons and ions is an inner force. In a plasma of any density, the
# sum of all forces on the ions is that of J x B and of the pressure, which are divergences.
@testset "Friction leaves the momentum of ions with three charges unchanged" begin
    n, h = 32, 2.0^-12
    for (build, closure, options) in (
        (HybridStepper, THERMAL, (; η = 0.3)),
        (HybridStepper, THERMAL, (; ηH = 0.1)),
        (HybridStepper, HEATED, LOSSES),
        (CAMCLStepper, THERMAL, LOSSES),
        (HybridStepper, HEATED, VISCOUS),
        (CAMCLStepper, THERMAL, VISCOUS),
    )
        g = FourierGrid((n,), (LENGTH,))
        st = build(g, physics(closure; options...), TSC(), 0)
        nodes = g.dx[1] .* (0:n-1)
        st.fields.B[1] .= 0.4
        st.fields.B[2] .= cos.(K .* nodes) .+ 0.3 .* sin.(3K .* nodes)
        st.fields.B[3] .= sin.(2K .* nodes)
        fill!(st.fields.pe, 0.3)
        ions = map(1:3) do q
            ps = ParticleSet{1,Float64}(4n; q, m = 2q - 1)
            k = 1:4n
            ps.x[1] .= LENGTH .* mod.(0.618 .* k .+ q / 7, 1)
            ps.weight .= LENGTH / 4n .* (1 .+ 0.8 .* cos.(q * K .* ps.x[1])) ./ q
            foreach((v, c) -> v .= 0.3c / q .+ 0.2 .* sin.(c .* k), ps.v, 1:3)
            return ps
        end
        initialize!(st, ions)
        before = collect(total_momentum(ions))
        # The velocities move on by half a step, up to an error of the order h^2.
        take_step!(st, ions, h, 2)
        force = (collect(total_momentum(ions)) - before) / (h / 2)
        @test maximum(abs, force) < 1e-2
    end
end

# Charges of one and two with q^2/m = 1 and 4/5 at the charge density 1.2.
@testset "The recommended step resolves the friction between species" begin
    recommend(ions; options...) = recommended_dt(
        first(plasma(HybridStepper, THERMAL, ions; η = 72));
        NB = 100,
        Ω_ci = 1 / 100,
        options...,
    )
    @test recommend(BOTH) ≈ 0.8 * 2 / (72 * 1.2) rtol = 8eps()
    @test recommend(BOTH; safety = 1 / 2) ≈ 1 / (72 * 1.2) rtol = 8eps()
    @test recommend([PROTONS]) > 2recommend(BOTH)
end

# At the temperature 1/4 a unit resistivity becomes 8 Z, and Z = 1 for protons.
@testset "The recommended step resolves the diffusion by Coulomb collisions" begin
    model, closure = CoulombHybridModel, IsothermalElectrons(1 / 4)
    constant, _ = plasma(HybridStepper, closure, [PROTONS]; η = 8 * 9)
    coulomb, ions = plasma(HybridStepper, closure, [PROTONS]; resistivity = 9)
    @test recommended_dt(coulomb) ≈ recommended_dt(constant) rtol = 8eps()
    # A restored state and a plasma of two species have their own limits.
    both, species = plasma(HybridStepper, closure, BOTH; resistivity = 9)
    Z = (0.6 + 4 * 0.3) / 1.2
    limit = recommended_dt(both; NB = 100, Ω_ci = 1 / 100)
    @test limit ≈ 0.8 * 2 / (8 * 9 * Z * 1.2) rtol = 8eps()
    path = joinpath(mktempdir(), "state")
    save_checkpoint(path, both, species)
    fresh = HybridStepper(both.g, model(closure; resistivity = 9), CIC(), 0)
    load_checkpoint!(fresh, deepcopy(species), path)
    @test recommended_dt(fresh; NB = 100, Ω_ci = 1 / 100) == limit

    # The smallest density is 0.6. The largest k is that of the last mode with a derivative, 3 K.
    viscous, _ = plasma(HybridStepper, closure, [PROTONS]; resistivity = 0, viscosity = 9)
    constant, _ = plasma(HybridStepper, closure, [PROTONS]; ηH = 4 / 3 * 9 / 0.6^2)
    @test recommended_dt(viscous) ≈ recommended_dt(constant) rtol = 8eps()
    drag = 4 / 3 * 9 * (3K)^2 / 0.6
    @test recommended_dt(viscous; NB = 10^6, Ω_ci = 1e-6) ≈ 0.8 * 2 / drag rtol = 8eps()

    unstarted = HybridStepper(both.g, model(closure; resistivity = 9), CIC(), 0)
    charged = ParticleSet{1,Float64}(1; q = 2)
    cold, protons = plasma(HybridStepper, HEATED, [PROTONS]; resistivity = 9)
    fill!(cold.fields.pe, 0)
    check_rejected(
        () -> step!(cold, protons, 1 / 1024),
        "positive electron temperature",
        cold,
        protons,
    )
    check_inputs(
        "known after the start" => () -> recommended_dt(unstarted),
        "needs a collection for ions" => () -> init!(unstarted, charged),
        "resistivity must be finite and non-negative" => () -> model(closure; resistivity = -1),
        "needs a positive resistivity or viscosity" => () -> model(closure; resistivity = 0),
        "electron temperature must be finite" =>
            () -> model(IsothermalElectrons(0); resistivity = 1),
        "needs isothermal, polytropic or scalar" =>
            () -> model(EvolvingElectrons(5 / 3); resistivity = 1),
        "requires de2 = 0" => () -> model(HEATED; resistivity = 1, de2 = 1),
    )
end

# At unit charge density, with the ions at rest and B along z, the y
# component of E is just η J_y. For a single charge q, η = η₁ q / Te^(3/2).
@testset "Coulomb diffusion survives extreme temperature and charge factors" begin
    for (T, hot, cold, tiny) in ((Float32, 86, -100, -99), (Float64, 684, -718, -715))
        g = FourierGrid((CELLS,), (T(LENGTH),))
        large, small = exponent(floatmax(T)), exponent(nextfloat(zero(T)))
        # Te^(3/2) overflows, vanishes or rounds to a few subnormal quanta.
        # The final two rows instead overflow or erase the product η₁ q.
        for (t, r, q) in (
            (hot, large, 1),
            (cold, small + 8, 1),
            (tiny, small, 1),
            (hot - 2, large, 2),
            (-2, small, 1 / 2),
        )
            temperature, coefficient = ldexp(one(T), t), ldexp(one(T), r)
            expected = T(BigFloat(q) * coefficient / sqrt(BigFloat(temperature)^3))
            ions = ParticleSet{1,T}(CELLS; q)
            ions.x[1] .= NODES
            ions.weight .= DX / q
            model = CoulombHybridModel(IsothermalElectrons(temperature); resistivity = coefficient)
            st = HybridStepper(g, model, CIC(), 0)
            st.fields.B[3] .= sinpi.(2 .* NODES ./ LENGTH)
            init!(st, [ions])
            @test all(==(expected), st.friction.resistivity)
            @test st.fields.E[2] == expected .* st.fields.J[2]
        end
        # In transport the pressure and density can both fit even though
        # their quotient overflows or rounds to zero.
        for (tp, tn, r) in ((large - 6, -10, large), (small, 2, small))
            p, n, coefficient = ldexp.(one(T), (tp, tn, r))
            expected = T(BigFloat(coefficient) / sqrt((BigFloat(p) / n)^3))
            ions = ParticleSet{1,T}(CELLS)
            ions.x[1] .= NODES
            ions.weight .= DX * n
            model = CoulombHybridModel(HEATED; resistivity = coefficient)
            st = HybridStepper(g, model, CIC(), 0)
            st.fields.pe .= p
            init!(st, ions)
            @test all(==(expected), st.friction.resistivity)
        end
    end
end

@testset "Coulomb diffusion uses the polytropic temperature at the density floor" begin
    for (T, r, s, t, k, a) in
        ((Float32, -124, 25, 87, -120, 80), (Float64, -1000, 74, 574, -861, 600))
        scale(i) = ldexp(one(T), i)
        g = FourierGrid((CELLS,), (T(LENGTH),))
        # The reference temperature rounds to two subnormal quanta instead
        # of 1.5. In the other rows the ratio or its power leaves the grid range.
        for (p0, n0, γ, n, coefficient) in (
            (T(1.5) * scale(r), scale(s), T(2), scale(t), scale(k)),
            (one(T), scale(-a), T(0.5), scale(a), one(T)),
            (one(T), scale(a), T(0.5), scale(-a), one(T)),
            (scale(3a ÷ 2), one(T), T(3), scale(-a), scale(-3a ÷ 4)),
        )
            c = PolytropicElectrons(p0, n0, γ)
            model = CoulombHybridModel(c; resistivity = coefficient, nfloor = n)
            temperature = BigFloat(p0) * (BigFloat(n) / n0)^γ / n
            expected = T(BigFloat(coefficient) / sqrt(temperature^3))
            @test H._closure_temperature(c, n) === T(temperature)
            for build in (HybridStepper, CAMCLStepper)
                ions = ParticleSet{1,T}(CELLS)
                ions.x[1] .= NODES
                ions.weight .= DX * n
                ions.weight[2:2:end] ./= 2
                st = build(g, model, CIC(), 0)
                st.fields.B[3] .= sinpi.(2 .* NODES ./ LENGTH)
                initialize!(st, ions)
                @test all(==(expected), st.friction.resistivity)
                @test st.fields.E[2] == expected .* st.fields.J[2]
            end
        end
    end
end

# Ions at the cell centers with a small displacement a*cos(K*x) deposit the density
# n = 1 + (2a/dx)*sin(K*dx/2)*sin(K*x) on the nodes. The mean of E = -Te*n' over two nodes
# contains cos(K*dx/2), so each ion oscillates with w^2 = Te*K*sin(K*dx)/dx.
@testset "An ion-acoustic wave oscillates at its discrete frequency" begin
    centers, resting = NODES .+ DX / 2, (; PROTONS..., n = 1.0, v = zeros(3))
    for build in (HybridStepper, CAMCLStepper)
        a, u = 2.0^-27, 2.0^-28
        st, ions = plasma(build, THERMAL, [resting]; guide = 0, b = 0)
        ions.x[1] .= centers .+ a .* cos.(K .* centers)
        ions.v[1] .= u .* cos.(K .* centers)
        initialize!(st, ions)
        square = 0.2 * K * sin(K * DX) / DX
        # The velocity starts at the time zero and moves on by half of each step around it.
        for (h, kick) in ((1 / 4, 1 / 8), (1 / 8, 3 / 16))
            u -= kick * square * a
            a += h * u
            take_step!(st, ions, h, 2)
        end
        @test ions.x[1] ≈ centers .+ a .* cos.(K .* centers) atol = 32eps()
        @test ions.v[1] ≈ u .* cos.(K .* centers) atol = 32eps()
        field = -0.2 * K * 2a / DX * sin(K * DX / 2) .* cos.(K .* NODES)
        @test st.fields.E[1] ≈ field atol = 32eps()
    end
end

# The change q*E*h/m of a velocity can be an ordinary number although q/m is none.
@testset "The ratio of charge and mass can leave the number range" begin
    extremes = ((1.0, 2.0^-1074, 2.0^-1021, 2.0^-61), (2.0^-1074, 2.0^600, 2.0^400, 2.0^400))
    for build in (HybridStepper, CAMCLStepper), (q, m, h, E) in extremes
        ion = (; q, m, n = 0.0, x = 0.0, v = zeros(3))
        st, species = plasma(build, IsothermalElectrons(0), [ion, ion]; guide = 0, b = 0)
        fill!(st.fields.E[3], E)
        take_step!(st, species, h, 2)
        kick = big(q) * E * h / 2m
        @test all(ps -> all(==(kick), ps.v[3]), species)
    end
end

@testset "The moments are the density and the mean velocity above the floor" begin
    g, f = FourierGrid((4,), (4.0,)), H.HybridFields{1,Float64}((4,))
    # Half of the first ion belongs to each of the nodes 2 and 3. A quarter of the second one
    # belongs to node 1 and the rest to node 4, where the floor replaces the density.
    function ion(x, weight, v, q)
        ps = ParticleSet{1,Float64}(1; q)
        ps.x[1][1], ps.weight[1] = x, weight
        foreach(fill!, ps.v, v)
        return ps
    end
    pair = ParticleSet{1,Float64}(2; q = 3)
    pair.x[1] .= [1.5, 3.25]
    pair.weight .= [4, 1]
    foreach((v, values) -> v .= values, pair.v, ([1, 4], [-2, 8], [4, 0]))
    # One population gives the number density, whatever its charge.
    @test H.compute_moments!(f, pair, g, CIC(), 1) === f
    @test f.n == [0.25, 2, 2, 0.75]
    @test f.ui == ([1, 1, 1, 3], [2, -2, -2, 6], [0, 4, 4, 0])
    # Several populations are weighted with their charge.
    species = [ion(1.5, 4, (1, -2, 4), 2), ion(3.25, 1, (4, 8, 0), 1 / 2)]
    for options in ((;), (; works = [zeros(1), zeros(1)]))
        @test H.compute_moments_multi!(f, species, g, CIC(), 1; options...) === f
        @test f.n == [0.125, 4, 4, 0.375]
        @test f.ui == ([0.5, 1, 1, 1.5], [1, -2, -2, 3], [0, 4, 4, 0])
    end
    check_inputs(
        "nfloor must be finite and positive" => () -> H.compute_moments!(f, pair, g, CIC(), 0),
        "nfloor must be finite and positive" =>
            () -> H.compute_moments_multi!(f, species, g, CIC(), 0),
    )
end

@testset "A restart repeats the next step bit for bit" begin
    with(; change...) = state -> merge(state, values(change))
    for (build, refused) in (
        HybridStepper => [
            "integrator camcl" => with(; integrator = :camcl),
            "last_dt must be zero" => with(; last_dt = 0.0),
            "missing required fields: J" => state -> Base.structdiff(state, (; J = 0)),
        ],
        CAMCLStepper => [
            "integrator rk4" => with(; integrator = :rk4),
            "missing required fields: Blag" => state -> Base.structdiff(state, (; Blag = 0)),
            "cl_h type Float32" => with(; cl_h = 1.0f0),
            "cl_h must be finite" => with(; cl_h = -1.0),
            "cl_live must be a Bool" => with(; cl_live = 1),
            "requires positive cl_h" => with(; cl_h = 0.0),
            "substep exceeds half the last interval" => with(; cl_live = true, cl_h = 1 / 8),
            "checkpoint CAM-CL field must be finite" =>
                state -> begin
                    state.Blag[1][1] = Inf
                    merge(state, (cl_live = true,))
                end,
        ],
    )
        push!(
            refused,
            "missing required fields: friction" =>
                state -> Base.structdiff(state, (; friction = 0)),
            "one stored vector field per ion species" =>
                state -> merge(state, (; friction = state.friction[1:1])),
            "checkpoint ion friction must be finite" =>
                state -> (state.friction[2][3][1] = NaN; state),
            "checkpoint J must be finite" => state -> (state.J[1][1] = -Inf; state),
        )
        fresh() = plasma(build, THERMAL, BOTH; η = 0.02)
        check_restart(fresh, (st, ions) -> take_step!(st, ions, 1 / 8, 2); refused)
        coulomb() = plasma(build, THERMAL, [PROTONS]; resistivity = 0.005)
        refused = [
            "resistivity must be finite and nonnegative" =>
                state -> merge(state, (; resistivity = -state.resistivity)),
            "missing required fields: friction_density" =>
                state -> Base.structdiff(state, (; friction_density = 0)),
            "checkpoint ion friction must be finite" =>
                state -> (state.friction[1][1][1] = Inf; state),
        ]
        check_restart(coulomb, (st, ions) -> take_step!(st, ions, 1 / 8, 2); refused)
    end
end

@testset "A restored plasma uses the saved electron viscosity" begin
    for (build, closure) in ((HybridStepper, HEATED), (CAMCLStepper, THERMAL))
        fresh(r, μ) = plasma(build, closure, [PROTONS]; resistivity = r, viscosity = μ)
        advance!(run) = take_step!(run..., 1 / 512, 2)
        for (μ, previous) in ((0.01, 0.0), (0.0, 0.01))
            original = fresh(0.005, μ)
            advance!(original)
            in_directory() do directory
                raw, archive = joinpath(directory, "state"), joinpath(directory, "archive")
                save_checkpoint(raw, original...)
                archive_run(archive, original...; rng_seed = 1)
                advance!(original)
                expected = saved_state(original...)
                for (load!, path) in ((load_checkpoint!, raw), (load_archive!, archive))
                    restored = fresh(0.005, previous)
                    load!(restored..., path)
                    advance!(restored)
                    @test isempty(differences(saved_state(restored...), expected))
                end
            end
        end
        # Restarting from time zero can also turn off the Coulomb term alone.
        st, ions = fresh(0.005, 0.01)
        pure = fresh(0.0, 0.01)
        st.model = first(pure).model
        initialize!(st, ions)
        @test isempty(differences(saved_state(st, ions), saved_state(pure...)))
        # A stray cell would limit recommended_dt immediately after a restart.
        refused = [
            "checkpoint cell resistivity must vanish" =>
                state -> (state.resistivity[end] = value; state) for
            value in (2.0^30, nextfloat(0.0))
        ]
        check_restart(() -> fresh(0.0, 0.01), (st, ions) -> advance!((st, ions)); refused)
    end
end

@testset "Viscosity pushes the ions without a resistive recoil" begin
    for (build, closure) in
        ((HybridStepper, THERMAL), (HybridStepper, HEATED), (CAMCLStepper, THERMAL))
        fresh(ηH) = plasma(build, closure, BOTH; resistivity = 0.0, viscosity = 0.01, ηH)
        advance!(st, ions) = take_step!(st, ions, 1 / 512, 2)
        refused = [
            "checkpoint ion recoil must vanish" =>
                state -> (state.friction[end][2][end] = value; state) for
            value in (16.0, nextfloat(0.0))
        ]
        check_restart(() -> fresh(0.0), advance!; refused)
        # Recoil still removes the hyperresistive field from the ion force.
        @test any(!iszero, first(fresh(0.002)).friction.recoil[2][2])
        check_restart(() -> fresh(0.002), advance!)
    end
end

@testset "The field step uses grid precision for every integer count" begin
    for build in (HybridStepper, CAMCLStepper)
        native = plasma(build, THERMAL, BOTH)
        wide = plasma(build, THERMAL, BOTH)
        # Exercise the bootstrap and the persistent CAM-CL pair with h = 1/24.
        for _ = 1:2
            take_step!(native..., 1 / 8, 3)
            take_step!(wide..., 1 / 8, big(3))
            @test isempty(differences(saved_state(wide...), saved_state(native...)))
        end
    end
end

@testset "Invalid steps and ions leave the plasma unchanged" begin
    # A step of zero length does not use up the first half step either.
    for (build, least) in ((HybridStepper, 1), (CAMCLStepper, 2))
        st, ions = plasma(build, THERMAL, BOTH)
        before = saved_state(st, ions)
        @test take_step!(st, ions, 0, least) === st
        @test isempty(differences(saved_state(st, ions), before))
        take_step!(st, ions, 1 / 8, least)
        for (message, h, NB) in (
            ("does not advance the clock", 1e-300, least),
            ("requires NB >= $least magnetic subcycles", 1 / 8, least - 1),
            ("dt/NB must remain nonzero", 2floatmin(), typemax(Int)),
            ("dt/NB must remain nonzero", 2floatmin(), big(typemax(Int))),
            ("NB must fit in Int", 1 / 8, big(typemax(Int)) + 1),
            ("nonzero dt must survive conversion", big"1e-400", least),
            ("requires nonnegative dt", -1 / 8, least),
        )
            check_rejected(() -> take_step!(st, ions, h, NB), message, st, ions)
        end
        # The time cannot be shorter than the last step.
        st.time[] = 0
        @test_throws "inconsistent with its completed clock" take_step!(st, ions, 1 / 8, least)
    end
    st, ions = plasma(HybridStepper, THERMAL, BOTH)
    protons, alphas = ions
    x, v = alphas.x, alphas.v
    twice = (v[1], v[2], v[1])
    alias = ParticleSet{1,Float64}(x, twice, alphas.weight, alphas.id, alphas.tag, 2.0, 5.0)
    function changed(change!)
        species = deepcopy(ions)
        change!(last(species))
        return species
    end
    for (message, species) in (
        "components must not alias" => [protons, alias],
        "must have independent particle storage" => [protons, protons],
        "ion charge must be positive" => changed(ps -> ps.q = -2),
        "arrays must have length 8" => changed(ps -> pop!(ps.id)),
        "position x[1][3] must be finite" => changed(ps -> ps.x[1][3] = NaN),
        "particle 3 velocity component 2 must be finite" => changed(ps -> ps.v[2][3] = Inf),
        "weights must be finite and nonnegative" => changed(ps -> ps.weight[3] = -1),
    )
        check_rejected(() -> step!(st, species, 1 / 8), message, st, ions)
        @test_throws message init!(st, species)
    end
end

@testset "Invalid models are rejected" begin
    evolving, transport, tensor = EvolvingElectrons(), TransportElectrons(), EvolvingCGLElectrons()
    grid = FourierGrid((CELLS,), (LENGTH,))
    at_precision(T, closure; options...) =
        H._validate_evolving_model(HybridModel(closure; options...), T)
    st, _ = plasma(CAMCLStepper, THERMAL, [PROTONS])
    check_inputs(
        "η must be finite and non-negative" => () -> HybridModel(THERMAL; η = -1),
        "ηH must be finite and non-negative" => () -> HybridModel(THERMAL; ηH = -1),
        "nfloor must be finite and positive" => () -> HybridModel(THERMAL; nfloor = 0),
        "de2 must be finite and non-negative" => () -> HybridModel(THERMAL; de2 = -1),
        "EvolvingElectrons requires η = ηH = de2 = 0" => () -> HybridModel(evolving; η = 1),
        "scalar electron transport requires de2 = 0" => () -> HybridModel(transport; de2 = 1),
        "require eta = etaH = de2 = 0" => () -> HybridModel(tensor; ηH = 1),
        "γ must be greater than one at grid precision" =>
            () -> at_precision(Float32, EvolvingElectrons(1 + 1e-12)),
        "nfloor must be finite" => () -> at_precision(Float32, evolving; nfloor = 1e-60),
        "transport η underflows" => () -> at_precision(Float32, transport; η = 1e-60),
        "transport ηH underflows" => () -> at_precision(Float32, transport; ηH = 1e-60),
        "require a Float32/64 grid" => () -> at_precision(Float16, tensor),
        "nfloor must be finite" => () -> at_precision(Float32, tensor; nfloor = 1e-60),
        "minimum_B must be finite" => () -> at_precision(Float32, EvolvingCGLElectrons(1e-60)),
        "midpoint density must be finite and at least nfloor = 1.0" =>
            () -> H._validate_transport_density([1.0, 0.5], 1.0, "midpoint"),
        "density must be finite" => () -> H._validate_transport_density([Inf], 1.0, "carried"),
        "CAMCLStepper does not evolve" => () -> CAMCLStepper(grid, HybridModel(evolving), CIC(), 0),
        "does not support anisotropic (CGL)" =>
            () -> CAMCLStepper(grid, HybridModel(CGLElectrons(1, 1, 1, 1)), CIC(), 0),
        "CAM-CL needs NB ≥ 2" => () -> H._cl_subcycle_B!(st, 1 / 8, 1),
        "workspace length must be nonnegative" =>
            () -> H._resize_hybrid_particle_workspaces!(st, -1),
        "gradual underflow" => () -> without_subnormals(() -> HybridModel(tensor)),
    )
end
