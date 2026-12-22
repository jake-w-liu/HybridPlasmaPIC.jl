# One stage of the centered electron pressure equation: conduction, boundary heat, sources.
include("support/open_hall.jl")

# Both x faces have half cells. The transverse axes are periodic. If there are three planes,
# both neighbors of the middle one are half cells.
grid(T, planes = 5) = MixedShockOperators((planes, 4, 3), (T(1), T(3), T(6)))
const SERIAL = (nothing, nothing, nothing)

# An edge stores the heat that its lower cell gains from the upper one.
value(pair) = Q(pair[1]) + Q(pair[2])
function gained_heat(op, transfer, I)
    return total(1:3) do d
        below = neighbor(op, I, d, -1)
        value(transfer[d][I]) - (below === nothing ? 0 : value(transfer[d][below]))
    end
end

# Double-double terms keep about 104 bits, and a sum of them loses a few more.
near(a, b, scale) = abs(a - b) <= scale / big(2)^98

# Double-double arithmetic needs subnormal numbers. Without them everything must be rational.
in_mode(f, flush) = flush ? without_subnormals(f) : f()

# A parameter is a number or a profile.
at(value::Number, _) = value
at(values, I) = values[I]

# The law of one cell that gains `heat` by conduction. The advective rate is
# -γ*div(p*ue) + (γ - 1)*ue.grad(p). At an x face the upwind trace replaces the outflow p*ue.
# A power W raises the pressure at the rate (γ - 1)*W/V, and relaxation adds ν*(Θ*n - p). The
# sum is rounded once after each part.
function exact_cell(op, γ, inflow, cell, heat, bath, relaxation)
    once(x) = H._from_exact(typeof(cell.pressure), x)
    ions, currents, reciprocal, gradients = cell.row
    velocity = Q.(ions) .- Q.(currents) .* Q(reciprocal)
    work, V, area = sum(velocity .* Q.(gradients)), volume(op, cell.index), prod(Q, op.dx[2:3])
    p, n = Q(cell.pressure), Q(cell.density)
    rate, outflow, received, affinity = -γ * Q(cell.divergence) + (γ - 1) * work, Q(0), Q(0), Q(0)
    if cell.side != 0
        normal = cell.side == 1 ? -1 : 1
        outward = normal * velocity[1]
        outflow = outward * (outward < 0 ? Q(inflow[cell.side]) : p)
        rate += γ * (normal * Q(cell.flux) - outflow) * area / V
        if haskey(bath, :flux)
            received = -area * bath.flux
        else
            received = H._open_hall_heat_term(area * bath.coefficient * (bath.temperature - p / n))
            affinity = n / p - 1 / bath.temperature
        end
    end
    advective = once(rate)
    rate += (γ - 1) * heat / V
    conducted = once(rate)
    rate += (γ - 1) * received / V
    heated = once(rate)
    ν, target = Q(at(relaxation.rate, cell.index)), Q(at(relaxation.temperature, cell.index))
    source = ν * (target * n - p)
    relaxed = once(rate + source)
    energy(after, before) = V * (Q(after) - Q(before)) / (γ - 1)
    return (;
        rates = (; advective, conducted, heated, relaxed),
        side = cell.side,
        power = energy(relaxed, 0),
        work = V * work,
        enthalpy = γ / (γ - 1) * area * outflow,
        received,
        affinity,
        source = energy(source, 0),
        entropy = energy(conducted, advective) * n / p,
        stored = (energy(conducted, advective), energy(heated, conducted), energy(relaxed, heated)),
    )
end

# At the time 3/4 the affine flux is -1/8, the relaxing bath has the temperature
# (1/4*2 + 3/4*1/2)/(1/4 + 3/4), and the finite bath holds the energy 5. The wide numbers
# leave the range of double-double arithmetic in Float64.
const RELAXING = (initial = 2, asymptote = 1 / 2, timescale = 1 / 4)
const BATHS = (
    (
        false,
        (
            (coefficient = 3 / 8, temperature = 2, heat_capacity = 2),
            (outward_flux = (intercept = 1 / 4, slope = -1 / 2),),
        ),
        ((coefficient = 3 // 8, temperature = 5 // 2), (flux = -1 // 8,)),
    ),
    (
        true,
        ((coefficient = 1 / 4, temperature = 3), (coefficient = 3 / 8, temperature = RELAXING)),
        ((coefficient = 1 // 4, temperature = Q(3)), (coefficient = 3 // 8, temperature = 7 // 8)),
    ),
)

@testset "The pressure rate of a stage is its exact law rounded once" begin
    for T in (Float32, Float64), (wide, spec, bath) in BATHS
        rng, γ, inflow = Xoshiro(67), T(5 / 3), (T(5 / 4), T(7 / 8))
        op = grid(T, T == Float32 ? 3 : 5)
        powers = wide ? (T == Float32 ? (-30:30) : (-340:150)) : (-1:1)
        number() = ldexp(randn(rng, T), rand(rng, powers))
        scalar() = [number() for _ in CartesianIndices(op.n)]
        vector() = (scalar(), scalar(), scalar())
        ions, currents, gradients, flux = vector(), vector(), vector(), vector()
        divergence, pressure, density = scalar(), abs.(scalar()), abs.(scalar())
        # In the wide case all cells relax alike. Otherwise some have the reference temperature
        # or no relaxation. In others the electrons move much more slowly than ions and current,
        # or they rest. Every second one of these has no advective rate at all.
        parameter() = wide ? abs(number()) : abs.(scalar())
        relaxation = (rate = parameter(), temperature = parameter())
        for k in eachindex(pressure)
            k % 8 == 0 && ((density[k], pressure[k]) = (1, at(relaxation.temperature, k)))
            wide || k % 9 == 0 && (relaxation.rate[k] = 0)
            foreach((u, J) -> k % 6 == 0 && (u[k] = J[k] / density[k]), ions, currents)
            foreach(a -> k % 7 == 0 && (a[k] = 0), (ions..., currents...))
            k % 14 == 0 && (divergence[k] = 0)
        end
        reciprocal = inv.(density)
        transfer = map(a -> map(x -> (Float64(x), Float64(x) * eps() / 4), a), vector())
        transfer[1][end, :, :] .= Ref((0.0, 0.0))
        constants = H._open_hall_rate_constants(op, γ, inflow)
        cells, relaxed, advective = [], similar(pressure), similar(pressure)
        for (k, I) in enumerate(CartesianIndices(pressure))
            side = I[1] == 1 ? 1 : I[1] == op.n[1] ? 2 : 0
            local_values(arrays) = map(a -> a[I], arrays)
            u, J, slopes = map(local_values, (ions, currents, gradients))
            row = (u, J, reciprocal[I], slopes)
            numbers = local_values((; divergence, flux = flux[1], pressure, density))
            cell = (; index = I, side, region = side == 0 ? 2 : 1, row, numbers...)
            electrons = Q(row[1][1]) - Q(row[2][1]) * Q(row[3])
            stream = H._open_hall_pressure_flux(cell.pressure, row[1][1], row[2][1], row[3])
            @test stream === H._from_exact(T, Q(cell.pressure) * electrons)
            edges, heat = H._open_hall_cell_heat(transfer, SERIAL, I), gained_heat(op, transfer, I)
            rates, certain = H._open_hall_certified_cell(T, constants, cell, edges, relaxation)
            law(bath) = exact_cell(op, Q(γ), inflow, cell, heat, bath, relaxation)
            # Only nearly resting electrons at an x face need rationals.
            wide || (side != 0 && k % 6 == 0) || @test certain
            if certain
                # These rates leave out the bath.
                exact = law((; flux = 0)).rates
                @test rates[keys(exact)] == exact
            end
            push!(cells, law(get(bath, side, nothing)))
            relaxed[I], advective[I] = last(cells).rates.relaxed, last(cells).rates.advective
        end
        stage = (; pressure, density, ions, currents, reciprocal, gradients, flux, divergence)
        faces = H._open_hall_bath_faces(spec, T; allow_affine = true, allow_finite = true)
        hot = H._open_hall_bath_stage_faces(faces, constants.area, Q(3 // 4), (Q(5), nothing))
        out, sources = similar(pressure), (transfer, SERIAL, faces, hot, relaxation)
        totals = H._open_hall_pressure_cells!(out, stage, constants, sources...)
        @test out == relaxed
        add(f) = total(f, cells)
        on_face(f, side) = add(c -> c.side == side ? f(c) : 0)
        by_face(f) = (on_face(f, 1), on_face(f, 2))
        @test totals.power == add(c -> c.power) && totals.work == add(c -> c.work)
        @test totals.faces == by_face(c -> c.enthalpy)
        @test totals.conduction.energy == add(c -> c.stored[1])
        @test near(totals.conduction.entropy, add(c -> c.entropy), add(c -> abs(c.entropy)))
        boundary = totals.bath
        @test boundary.inward == by_face(c -> max(c.received, 0))
        @test boundary.outward == by_face(c -> max(-c.received, 0))
        @test boundary.represented_inward == by_face(c -> c.stored[2])
        ideal = add(c -> c.received * c.affinity)
        @test near(boundary.ideal_joint_entropy, ideal, ideal)
        # The gas receives the rounded heat, and a finite bath loses the exact heat.
        lost = wide ? 0 : on_face(c -> (c.stored[2] - c.received) / bath[1].temperature, 1)
        joint = add(c -> c.stored[2] * c.affinity) + lost
        scale = ideal + add(c -> abs(c.stored[2] * c.affinity))
        @test near(boundary.represented_joint_entropy, joint, scale)
        @test totals.thermostat.heating == add(c -> max(c.source, 0))
        @test totals.thermostat.cooling == add(c -> max(-c.source, 0))
        @test totals.thermostat.represented == add(c -> c.stored[3])
        # Without heat and sources only the advection remains.
        wide && T == Float64 || continue
        off = (nothing, SERIAL, nothing, nothing, nothing)
        bare = H._open_hall_pressure_cells!(out, stage, constants, off...)
        @test out == advective && (bare.work, bare.faces) == (totals.work, totals.faces)
        @test bare.power == add(c -> c.power - sum(c.stored))
        @test bare.conduction === bare.bath === bare.thermostat === nothing
    end
end

@testset "Conduction along the grid axes follows Fourier's law on every edge" begin
    op, rng = grid(Float64, 3), Xoshiro(31)
    κ, h = (1.0, 0.5, 0.0), Q.(op.dx)
    law, transfer = H._open_hall_heat_law(op, κ), triple(_ -> fill((0.0, 0.0), op.n))
    # Ordinary and nearly equal temperatures, then pressures below the double-double range.
    # In the last case, subnormal numbers are flushed to zero.
    cases = ((1, 1, false), (1e-14, 1, false), (1, 1e-80, false), (1, 1, true))
    for (spread, level, flush) in cases
        p, n = (scale .* (1 .+ spread .* rand(rng, op.n...)) for scale in (level, 1.0))
        created = in_mode(flush) do
            H._open_hall_heat_edges!(transfer, SERIAL, law, p, n, nothing, SERIAL)
        end
        @test iszero(created.rest) == (level == 1 && !flush)
        Θ, entropy = Q.(p) ./ Q.(n), Q(0)
        for I in CartesianIndices(p), d = 1:3
            above = neighbor(op, I, d, 1)
            above === nothing && continue
            # An x edge has the area dy*dz, and the others belong to a cell of the volume V.
            conductance = Q(κ[d]) * (d == 1 ? h[2] * h[3] / h[1] : volume(op, I) / h[d]^2)
            heat = conductance * (Θ[above] - Θ[I])
            @test near(value(transfer[d][I]), heat, abs(heat))
            entropy += heat * (1 / Θ[I] - 1 / Θ[above])
        end
        @test near(Q(created), entropy, entropy)
    end
end

# Each node samples the gradients towards its neighbors on both sides, and an x end node uses
# its inner neighbor twice. With the harmonic mean m of the two temperatures and the gradient
# g of -1/Θ, the flux of half the node volume is
#
#     q = λ*S*[(κ∥*b0^2 + κ⊥*B^2)*m*g + (κ∥ - κ⊥)*B*(B.(m*g))]/(B^2 + b0^2)
#
# with the Spitzer factor S = min(1, Θ/Θ0)^(5/2). The limiter λ = c/(c + sum(m*|q|)) keeps the
# flux below the free flow c = α*p*sqrt(Θ/me). Both roots are rounded down to the precision T.
function aligned_heat(op, law, p, n, B)
    root(x) = Q(eltype(p)(sqrt(big(x)), RoundDown))
    Θ, h, b0 = Q.(p) ./ Q.(n), Q.(op.dx), Q(law.magnetic_scale)
    along = Q(law.parallel) - Q(law.perpendicular)
    gained, entropy = zeros(Rational{BigInt}, op.n), Q(0)
    for I in CartesianIndices(p), side in (-1, 1)
        σ = triple(d -> neighbor(op, I, d, side) === nothing ? -side : side)
        J = triple(d -> neighbor(op, I, d, σ[d]))
        m = map(j -> 2 * Θ[I] * Θ[j] / (Θ[I] + Θ[j]), J)
        g = m .* σ .* map(j -> 1 / Θ[I] - 1 / Θ[j], J) ./ h
        b, ratio = map(c -> Q(c[I]), B), Θ[I] / Q(law.reference_temperature)
        S = ratio >= 1 ? 1 : ratio^2 * root(ratio)
        isotropic = Q(law.parallel) * b0^2 + Q(law.perpendicular) * sum(abs2, b)
        q = S .* (isotropic .* g .+ along .* b .* sum(b .* g)) ./ (sum(abs2, b) + b0^2)
        if haskey(law, :alpha)
            free = Q(law.alpha) * Q(p[I]) * root(Θ[I] / Q(law.electron_mass))
            q = q .* free ./ (free + sum(m .* abs.(q)))
        end
        half = volume(op, I) / 2
        for d = 1:3
            heat = half * q[d] * m[d] * σ[d] / h[d]
            gained[I] += heat
            gained[J[d]] -= heat
        end
        entropy += half * sum(q .* g)
    end
    return gained, entropy
end

@testset "Conduction along the magnetic field follows the limited tensor law" begin
    classical =
        (parallel = 1, perpendicular = 1 / 64, reference_temperature = 1, magnetic_scale = 1 / 8)
    limited = merge(classical, (electron_mass = 1 / 4, alpha = 1 / 16))
    isotropic = merge(limited, (; perpendicular = 1))
    # Some or all nodes need rational arithmetic if the temperature is far below its reference,
    # if the pressure is tiny, or if subnormal numbers are flushed to zero.
    cold = merge(limited, (; reference_temperature = 2.0^60))
    tiny = merge(limited, (reference_temperature = 1e-30, electron_mass = 1e-30 / 4))
    ordinary = map(spec -> (spec, 1, false), (classical, limited, isotropic))
    cases = (ordinary..., (cold, 1, false), (tiny, 1e-30, false), (limited, 1, true))
    # Every case first has to clear what the one before it has left.
    transfer = triple(_ -> fill((0.0, 0.0), grid(Float64, 3).n))
    for T in (Float32, Float64), (spec, level, flush) in cases
        op, rng = grid(T, 3), Xoshiro(37)
        # Some temperatures are squares with exact roots, and some nodes have no field.
        p, n = (T(1 / 2) .+ rand(rng, T, op.n) for _ = 1:2)
        B = triple(_ -> randn(rng, T, op.n))
        for k in eachindex(p)
            k % 4 == 0 && ((p[k], n[k]) = (rand(rng, (1, 4, 9)) / 4, 1))
            k % 5 == 0 && foreach(b -> b[k] = 0, B)
        end
        p .*= T(level)
        law = H._open_hall_aligned_conductivity(spec, T; allow_limit = true)
        rule = H._open_hall_heat_law(op, law)
        created = in_mode(flush) do
            H._open_hall_heat_edges!(transfer, SERIAL, rule, p, n, B, SERIAL)
        end
        @test iszero(created.rest) == ((spec, level, flush) in ordinary)
        gained, entropy = aligned_heat(op, law, p, n, B)
        for I in CartesianIndices(p)
            @test near(gained_heat(op, transfer, I), gained[I], maximum(abs, gained))
        end
        @test near(Q(created), entropy, entropy)
    end
end

@testset "The bound of the heat loss leaves out an axis with a single cell" begin
    # The cells have the sides 1/2, 3 and 4. Conduction along the axes allows the losses κ/dx
    # through an x face and 2*κ/dz^2 across. The heat flux along the magnetic field is at most
    # 4*κ*(1/dx + 1/dz) = 9, and a cell loses it through two faces with the spacing dz.
    op = MixedShockOperators((3, 1, 2), (1.0, 3.0, 8.0))
    loss(κ) = H._open_hall_heat_loss_coefficients(op, H._open_hall_make_conduction(op, κ))
    @test loss((3.0, 5.0, 4.0)) == (6, 1 / 2)
    scales = (reference_temperature = 1, magnetic_scale = 1)
    @test loss((; parallel = 1, perpendicular = 1 / 2, scales...)) == (9, 9 / 2)
end

@testset "Values that double-double arithmetic cannot settle are left to rationals" begin
    # These sums and the products 3/2 * (1 + eps) and 3/2 * (1 + 3eps) lie halfway between two
    # numbers, so an error of any size decides about the rounding.
    for k in (0, 1)
        @test !last(H._open_hall_round_rate(Float64, (1 + k * eps(), eps() / 2, 1e-30)))
        @test !last(H._open_hall_certified_flux(1 + (2k + 1) * eps(), 3 / 2, 0.0, 1.0))
    end
    # The smallest number times a little less than 3/2 is nearest to the smallest number.
    @test H._open_hall_pressure_flux(5e-324, 3 / 2, 2.0^-60, 1.0) === 5e-324
    op = grid(Float64)
    without_subnormals() do
        @test H._open_hall_certified_flux(1.0, 1.0, 0.0, 1.0) == (0, false)
        @test isnan(H._open_hall_rate_constants(op, 5 / 3, (1.0, 1.0)).closure)
    end
end

@testset "A rate or a heat flow beyond the number range is refused" begin
    op, huge, rest = grid(Float64), floatmax(), (0.0, 0.0, 0.0)
    constants = H._open_hall_rate_constants(op, 5 / 3, (1.0, 1.0))
    function rate(; divergence = 0.0, heat = 0.0, bath = nothing, relaxation = nothing)
        row, index = (rest, rest, 1.0, rest), CartesianIndex(1, 1, 1)
        values = (; divergence, flux = 0.0, pressure = 1.0, density = 1.0)
        cell = (; index, side = 1, region = 1, row, values...)
        edges = triple(_ -> ((heat, 0.0), (0.0, 0.0)))
        return first(H._open_hall_exact_cell(Float64, constants, cell, edges, bath, relaxation))
    end
    @test rate().relaxed == 0
    # Both temperatures of the first edge are close to the end of the range.
    function conduct(κ)
        p, n, B = ones(op.n), ones(op.n), triple(_ -> zeros(op.n))
        p[1:2] .= huge
        n[1] = 1 / 4
        law, transfer = H._open_hall_heat_law(op, κ), triple(_ -> fill((0.0, 0.0), op.n))
        return H._open_hall_heat_edges!(transfer, SERIAL, law, p, n, B, SERIAL)
    end
    isotropic =
        (parallel = 8.0, perpendicular = 8.0, reference_temperature = 1.0, magnetic_scale = 1.0)
    check_inputs(
        "pressure_rate_range" => () -> rate(; divergence = huge),
        "conductive_rate_range" => () -> rate(; heat = huge),
        "bath_rate_range" => () -> rate(; bath = (; inward = Q(huge))),
        "thermostat_rate_range" => () -> rate(; relaxation = (rate = huge, temperature = 3.0)),
        "conductive_rate_range" => () -> conduct(8.0),
        "conductive_rate_range" => () -> conduct(isotropic),
    )
end

@testset "Invalid conductivities are refused" begin
    plane(T) = MixedShockOperators((3, 2), (T(1), T(1)))
    function conduct(spec; T = Float64, options...)
        return H._open_hall_make_conduction(plane(T), spec; options...)
    end
    graph = H._open_hall_pressure_graph(plane(Float64))
    scales = (reference_temperature = 1, magnetic_scale = 1)
    aligned(; changes...) = (; parallel = 1, perpendicular = 1 / 2, scales..., changes...)
    off = aligned(; parallel = 0, perpendicular = 0)
    @test all(isnothing, map(conduct, (nothing, 0, (0, 0), off)))
    names = "requires parallel, perpendicular, reference_temperature, magnetic_scale"
    check_inputs(
        "conductivity must be finite and nonnegative" => () -> conduct(-1),
        "conductivity disappears" => () -> conduct(1e-60; T = Float32),
        "one coefficient per spatial axis" => () -> conduct((1,)),
        names => () -> conduct((; parallel = 1)),
        names => () -> conduct(aligned(; extra = 1)),
        "magnetic_scale, electron_mass, alpha" => () -> conduct(aligned(; alpha = 1)),
        "cannot exceed its parallel value" => () -> conduct(aligned(; perpendicular = 2)),
        "reference_temperature must be" => () -> conduct(aligned(; reference_temperature = 0)),
        "not enabled" => () -> H._open_hall_aligned_conductivity(aligned(; alpha = 1), Float64),
        "constant scalar conductivity" => () -> conduct((1, 1); planar = true),
        "needs scalar, electron_mass" => () -> conduct((scalar = 1, alpha = 1); planar = true),
        "needs real electron_mass" =>
            () -> conduct((scalar = 1, electron_mass = 1, alpha = nothing); planar = true),
        "scalar or tensor conductivity" => () -> conduct((1, 1); donor_graph = graph),
    )
end

@testset "Invalid thermal faces are refused, and faces without heat are left out" begin
    function bath(face; T = Float64, allow_affine = true, allow_finite = true)
        faces = H._open_hall_bath_faces((face, nothing), T; allow_affine, allow_finite)
        return faces === nothing ? nothing : first(faces)
    end
    flux(value; options...) = bath((; outward_flux = value); options...)
    robin(temperature; T = Float64) = bath((; coefficient = 1, temperature); T)
    finite(; changes...) = (; coefficient = 1, temperature = 2, heat_capacity = 3, changes...)
    @test flux(0) === nothing && bath(finite(; coefficient = 0)) === nothing
    @test flux((intercept = 3, slope = 0)) == (; outward_flux = 3)
    @test robin((initial = 2, asymptote = 2, timescale = 1)) == (coefficient = 1, temperature = 2)
    line, slight = (intercept = 1, slope = 1), (initial = 1, asymptote = 1 + 1e-12, timescale = 1)
    faces = ((; outward_flux = 1), nothing)
    check_inputs(
        "requires a (left, right) pair" => () -> H._open_hall_bath_faces((nothing,), Float64),
        "affine heat flux requires (intercept, slope)" => () -> flux((; intercept = 1)),
        "outward heat flux must be finite" => () -> flux(line; allow_affine = false),
        "heat flux slope must be finite" => () -> flux((intercept = 1, slope = Inf)),
        "heat flux disappears" => () -> flux(1e-60; T = Float32),
        "requires the serial OpenHallHybrid" => () -> bath(finite(); allow_finite = false),
        "thermal face needs (coefficient, temperature)" => () -> bath((; coefficient = 1)),
        "finite nonnegative conductance" => () -> bath(finite(; coefficient = -1)),
        "conductance disappears" => () -> bath(finite(; coefficient = 1e-60); T = Float32),
        "bath temperature must be" => () -> robin(0),
        "bath heat capacity must be" => () -> bath(finite(; heat_capacity = Inf)),
        "(initial, asymptote, timescale)" => () -> robin((; initial = 1)),
        "temperature change disappears" => () -> robin(slight; T = Float32),
        "finite-capacity Robin" => () -> H._open_hall_make_bath(faces, Float64; donor = true),
        "requires its exact stage time" => () -> H._open_hall_flux_at(line, nothing),
        "nonnegative exact stage time" => () -> H._open_hall_temperature_at(RELAXING, Q(-1)),
        "needs stage energy" => () -> H._open_hall_bath_stage_faces((finite(), nothing), Q(1)),
    )
end

@testset "Invalid relaxation profiles are refused" begin
    parameters(T, spec) = H._open_hall_thermostat_parameters(T, (3, 2), spec)
    relax(rate, temperature = 1; T = Float64) = parameters(T, (; rate, temperature))
    @test relax(0) === nothing && relax(zeros(3, 2)) === nothing
    @test relax(1 / 4, 2) === (rate = 1 / 4, temperature = 2.0)
    check_inputs(
        "needs rate and temperature" => () -> parameters(Float64, (; rate = 1)),
        "thermostat rate is outside" => () -> relax(-1),
        "thermostat rate is outside" => () -> relax(-ones(3, 2)),
        "thermostat rate disappears" => () -> relax(1e-60; T = Float32),
        "thermostat temperature is outside" => () -> relax(1, 0),
        "thermostat temperature is outside" => () -> relax(1, zeros(3, 2)),
        "requires ordinary 2-D Array{Float64}" => () -> relax(ones(6)),
        "must have shape (3, 2)" => () -> relax(ones(2, 3)),
    )
end
