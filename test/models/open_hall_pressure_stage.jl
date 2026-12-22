# One stage of the centered electron pressure equation: conduction, boundary heat, sources.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
const H = HybridPlasmaPIC
const Q = H._exact_rational
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

# Which methods these tests compile.
const COMPILED = tempname()
const STREAM = open(COMPILED, "w")
const MARKS = Pair{String,Int}[]
mark(name) = (flush(STREAM); push!(MARKS, name => countlines(COMPILED)))
function report_compiled()
    close(STREAM)
    rows = readlines(COMPILED)
    kinds = Dict{String,Vector{Float64}}()
    names, first_row = Dict{String,Vector{Float64}}(), 1
    for (part, last_row) in MARKS
        empty!(kinds)
        for row in rows[first_row:last_row]
            hit = match(r"#= *([0-9.]+) ms =# precompile\(Tuple\{(.*)", row)
            hit === nothing && continue
            ms, kind = parse(Float64, hit[1]), hit[2]
            inner = match(r"^typeof\(Core.kwcall\), .*?, (typeof\([^)]*\))", kind)
            name = inner === nothing ? first(split(kind, ", ")) : "kw " * inner[1]
            test = occursin("open_hall", first(split(kind, "HybridPlasmaPIC")))
            package = occursin("HybridPlasmaPIC", name)
            origin = package ? "package" : test ? "test" : "other"
            for (table, key) in ((kinds, origin), (names, "$origin $name"))
                entry = get!(table, key, [0.0, 0.0])
                entry .+= (ms, 1)
            end
            ms > 300 && println("[compile] slow $(round(Int, ms)) ms ", first(kind, 300))
        end
        println("[compile] == $part: ", sort!(collect(kinds); by = first))
        first_row = last_row + 1
    end
    for (name, (ms, count)) in first(sort!(collect(names); by = x -> -x[2][1]), 150)
        cost = "$(lpad(round(Int, ms), 7)) ms $(lpad(Int(count), 4))  "
        println("[compile] ", cost, first(name, 160))
    end
end

const OLD_STDERR = stderr
redirect_stderr(STREAM)
ccall(:jl_force_trace_compile_timing_enable, Cvoid, ())

# Both x faces have half cells. The transverse axes are periodic.
grid(T) = MixedShockOperators((5, 4, 3), (T(1), T(2), T(3)))
volume(op, I) = prod(Q, op.dx[2:3]) * Q(op.sbp.H[I[1]])
const SERIAL = (nothing, nothing, nothing)

# The next cell along an axis, or nothing behind an x face.
function neighbor(op, I, axis, direction)
    j = I[axis] + direction
    axis == 1 && !(1 <= j <= op.n[1]) && return nothing
    return Base.setindex(I, mod1(j, op.n[axis]), axis)
end

# An edge stores the heat that its lower cell gains from the upper one.
value(pair) = Q(pair[1]) + Q(pair[2])
function gained_heat(op, transfer, I)
    return sum(1:3) do d
        below = neighbor(op, I, d, -1)
        value(transfer[d][I]) - (below === nothing ? 0 : value(transfer[d][below]))
    end
end

# Numbers with random signs, and with powers of two from a range as factors.
field(rng, op, T, powers) =
    [ldexp(randn(rng, T), rand(rng, powers)) for _ in CartesianIndices(op.n)]

# Double-double terms keep about 104 bits, and a sum of them loses a few more.
near(a, b, scale) = abs(a - b) <= scale / big(2)^98

# Double-double arithmetic needs subnormal numbers. Without them everything must be rational.
function in_mode(f, flush)
    set_zero_subnormals(flush)
    try
        return f()
    finally
        set_zero_subnormals(false)
    end
end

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
    source = Q(relaxation.rate[cell.index]) * (Q(relaxation.temperature[cell.index]) * n - p)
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
        ((outward_flux = 3 / 4,), (coefficient = 3 / 8, temperature = RELAXING)),
        ((flux = 3 // 4,), (coefficient = 3 // 8, temperature = 7 // 8)),
    ),
)

@testset "The pressure rate of a stage is its exact law rounded once" begin
    for T in (Float32, Float64), (wide, spec, bath) in BATHS
        rng, op, γ, inflow = Xoshiro(67), grid(T), T(5 / 3), (T(5 / 4), T(7 / 8))
        powers = wide ? (T == Float32 ? (-30:30) : (-340:150)) : (-1:1)
        scalar() = field(rng, op, T, powers)
        vector() = (scalar(), scalar(), scalar())
        ions, currents, gradients, flux = vector(), vector(), vector(), vector()
        divergence, pressure, density = scalar(), abs.(scalar()), abs.(scalar())
        relaxation = (rate = abs.(scalar()), temperature = abs.(scalar()))
        # Some cells have the reference temperature or no relaxation. In others the electrons
        # rest, or move much more slowly than ions and current.
        for k in eachindex(pressure)
            k % 8 == 0 && (density[k] = 1; relaxation.temperature[k] = pressure[k])
            k % 9 == 0 && (relaxation.rate[k] = 0)
            foreach((u, J) -> k % 6 == 0 && (u[k] = J[k] / density[k]), ions, currents)
            foreach(a -> k % 7 == 0 && (a[k] = 0), (ions..., currents...))
        end
        reciprocal = inv.(density)
        transfer = map(a -> map(x -> (Float64(x), Float64(x) * eps() / 4), a), vector())
        transfer[1][end, :, :] .= Ref((0.0, 0.0))
        constants = H._open_hall_rate_constants(op, γ, inflow)
        settled = 0
        cells = map(CartesianIndices(pressure)) do I
            side = I[1] == 1 ? 1 : I[1] == 5 ? 2 : 0
            at(arrays) = map(a -> a[I], arrays)
            row = (at(ions), at(currents), reciprocal[I], at(gradients))
            local_fields = at((; divergence, flux = flux[1], pressure, density))
            cell = (; index = I, side, region = side == 0 ? 2 : 1, row, local_fields...)
            electrons = Q(row[1][1]) - Q(row[2][1]) * Q(row[3])
            stream = H._open_hall_pressure_flux(cell.pressure, row[1][1], row[2][1], row[3])
            @test stream === H._from_exact(T, Q(cell.pressure) * electrons)
            edges, heat = H._open_hall_cell_heat(transfer, SERIAL, I), gained_heat(op, transfer, I)
            rates, certain = H._open_hall_certified_cell(T, constants, cell, edges, relaxation)
            law(bath) = exact_cell(op, Q(γ), inflow, cell, heat, bath, relaxation)
            if certain
                # These rates leave out the bath.
                exact = law((; flux = 0)).rates
                @test rates[keys(exact)] == exact
                settled += 1
            end
            law(get(bath, side, nothing))
        end
        # Only the four cells at an x face with nearly resting electrons need rationals.
        wide || @test settled >= length(cells) - 4
        stage = (; pressure, density, ions, currents, reciprocal, gradients, flux, divergence)
        faces = H._open_hall_bath_faces(spec, T; allow_affine = true, allow_finite = true)
        hot = H._open_hall_bath_stage_faces(faces, constants.area, Q(3 // 4), (Q(5), nothing))
        out, sources = similar(pressure), (transfer, SERIAL, faces, hot, relaxation)
        totals = H._open_hall_pressure_cells!(out, stage, constants, sources...)
        @test out == map(c -> c.rates.relaxed, cells)
        total(f) = sum(f, cells)
        by_face(f) = ntuple(side -> sum(c -> c.side == side ? f(c) : Q(0), cells), 2)
        @test totals.power == total(c -> c.power) && totals.work == total(c -> c.work)
        @test totals.faces == by_face(c -> c.enthalpy)
        @test totals.conduction.energy == total(c -> c.stored[1])
        @test near(totals.conduction.entropy, total(c -> c.entropy), total(c -> abs(c.entropy)))
        boundary = totals.bath
        @test boundary.inward == by_face(c -> max(c.received, 0))
        @test boundary.outward == by_face(c -> max(-c.received, 0))
        @test boundary.represented_inward == by_face(c -> c.stored[2])
        ideal = total(c -> c.received * c.affinity)
        @test near(boundary.ideal_joint_entropy, ideal, ideal)
        # The gas receives the rounded heat, and a finite bath loses the exact heat.
        lost = wide ? 0 : first(by_face(c -> (c.stored[2] - c.received) / bath[1].temperature))
        joint = total(c -> c.stored[2] * c.affinity) + lost
        scale = ideal + total(c -> abs(c.stored[2] * c.affinity))
        @test near(boundary.represented_joint_entropy, joint, scale)
        @test totals.thermostat.heating == total(c -> max(c.source, 0))
        @test totals.thermostat.cooling == total(c -> max(-c.source, 0))
        @test totals.thermostat.represented == total(c -> c.stored[3])
    end
end
mark("The pressure rate of a stage is its exact law roun")

@testset "Conduction along the grid axes follows Fourier's law on every edge" begin
    op, rng = grid(Float64), Xoshiro(31)
    κ, h = (1.0, 0.5, 0.0), Q.(op.dx)
    law, transfer = H._open_hall_heat_law(op, κ), ntuple(_ -> fill((0.0, 0.0), op.n), 3)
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
mark("Conduction along the grid axes follows Fourier's l")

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
        σ = ntuple(d -> neighbor(op, I, d, side) === nothing ? -side : side, 3)
        J = ntuple(d -> neighbor(op, I, d, σ[d]), 3)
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
    for T in (Float32, Float64), (spec, level, flush) in cases
        op, rng = grid(T), Xoshiro(37)
        # Some temperatures are squares with exact roots, and some nodes have no field.
        p, n = (T(1 / 2) .+ rand(rng, T, op.n) for _ = 1:2)
        B = ntuple(_ -> randn(rng, T, op.n), 3)
        for k in eachindex(p)
            k % 4 == 0 && ((p[k], n[k]) = (rand(rng, (1, 4, 9)) / 4, 1))
            k % 5 == 0 && foreach(b -> b[k] = 0, B)
        end
        p .*= T(level)
        law = H._open_hall_aligned_conductivity(spec, T; allow_limit = true)
        rule, transfer = H._open_hall_heat_law(op, law), ntuple(_ -> fill((0.0, 0.0), op.n), 3)
        created = in_mode(flush) do
            H._open_hall_heat_edges!(transfer, SERIAL, rule, p, n, B, SERIAL)
        end
        @test iszero(created.rest) == ((spec, level, flush) in ordinary)
        stored = map(I -> gained_heat(op, transfer, I), CartesianIndices(p))
        gained, entropy = aligned_heat(op, law, p, n, B)
        @test all(near.(stored, gained, maximum(abs, gained)))
        @test near(Q(created), entropy, entropy)
    end
end
mark("Conduction along the magnetic field follows the li")

@testset "Values that double-double arithmetic cannot settle are left to rationals" begin
    # These sums and the products 3/2 * (1 + eps) and 3/2 * (1 + 3eps) lie halfway between two
    # numbers, so an error of any size decides about the rounding.
    for k in (0, 1)
        @test !last(H._open_hall_round_rate(Float64, (1 + k * eps(), eps() / 2, 1e-30)))
        @test !last(H._open_hall_certified_flux(1 + (2k + 1) * eps(), 3 / 2, 0.0, 1.0))
    end
    op = grid(Float64)
    in_mode(true) do
        @test H._open_hall_certified_flux(1.0, 1.0, 0.0, 1.0) == (0, false)
        @test isnan(H._open_hall_rate_constants(op, 5 / 3, (1.0, 1.0)).closure)
    end
end
mark("Values that double-double arithmetic cannot settle")

@testset "A rate or a heat flow beyond the number range is refused" begin
    op, huge, rest = grid(Float64), floatmax(), (0.0, 0.0, 0.0)
    constants = H._open_hall_rate_constants(op, 5 / 3, (1.0, 1.0))
    function rate(; divergence = 0.0, heat = 0.0, bath = nothing, relaxation = nothing)
        row, index = (rest, rest, 1.0, rest), CartesianIndex(1, 1, 1)
        values = (; divergence, flux = 0.0, pressure = 1.0, density = 1.0)
        cell = (; index, side = 1, region = 1, row, values...)
        edges = ntuple(_ -> ((heat, 0.0), (0.0, 0.0)), 3)
        return first(H._open_hall_exact_cell(Float64, constants, cell, edges, bath, relaxation))
    end
    @test rate().relaxed == 0
    # Both temperatures of the first edge are close to the end of the range.
    function conduct(κ)
        p, n, B = ones(op.n), ones(op.n), ntuple(_ -> zeros(op.n), 3)
        p[1:2] .= huge
        n[1] = 1 / 4
        law, transfer = H._open_hall_heat_law(op, κ), ntuple(_ -> fill((0.0, 0.0), op.n), 3)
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
mark("A rate or a heat flow beyond the number range is r")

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
mark("Invalid conductivities are refused")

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
mark("Invalid thermal faces are refused, and faces witho")

@testset "Invalid relaxation profiles are refused" begin
    parameters(T, spec) = H._open_hall_thermostat_parameters(T, (3, 2), spec)
    relax(rate, temperature = 1; T = Float64) = parameters(T, (; rate, temperature))
    @test relax(0) === nothing && relax(zeros(3, 2)) === nothing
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
mark("Invalid relaxation profiles are refused")
ccall(:jl_force_trace_compile_timing_disable, Cvoid, ())
redirect_stderr(OLD_STDERR)
report_compiled()
