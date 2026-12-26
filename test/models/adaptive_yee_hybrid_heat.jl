# Heat of the electrons on an adaptive Yee mesh: sources, conduction laws and substeps. The
# plasma rests, so the heat changes only by them.
include("support/adaptive_yee_hybrid.jl")
include("../support/schedule_damage.jl")

const PULSE = (times = (0.0, 2STEP, 4STEP), gains = (0, 1, 0))

@testset "Constant and pulsed sources" begin
    # A triangular pulse over four steps has the mean gains 1/4, 3/4, 3/4 and 1/4.
    h, heater = Q(STEP), zeros(Int, 2, 2, 2)
    heater[1, 1, 1], heater[2, 1, 1] = 2, 1
    sources = ((power_density = 1 // 8,), (power_density = heater, envelope = PULSE))
    model, supply = at_rest(; electron_heat = 0, electron_heat_sources = sources), Q[]
    bound = model._state[].external_heat.sources
    a, b = bound
    message = "external heat profile or leaf supply changed"
    check_schedule_damage(
        (model,),
        () -> step!(model),
        () -> diagnose(model),
        SCHEDULE_ERROR => (b.envelope.prefix, 2, 1),
        message => (b.power_density, 1, 3),
        message => (a.per_step, 1, 3),
        "external heat sources changed" => (bound, 2, a),
    )
    for (n, gain) in enumerate((1 // 4, 1, 7 // 4, 2))
        next = sum(diagnose(model).electron_external_heat.next_leaf_supply)
        source = diagnose(step!(model)).electron_external_heat
        @test source.last_supply == next && push!(supply, next)[n] > 0
        @test source.cumulative_supply == sum(supply) == n * h / 8 * 6 + 3h * gain * 3 // 4
        # Refining the mesh between two steps adds no heat.
        n == 2 && regrid!(model, yee_mesh(CORNER))
        expected = [n * h / 8 + heater[base(a)...] * h * gain for a in leaves(model).addresses]
        @test heat_density(model) == expected
    end
    power = (electron_heat_power_density = heater, electron_heat_envelope = PULSE)
    single = advanced(at_rest(; electron_heat = 0, power...))
    @test heat_density(single) == [heater[base(a)...] * h / 4 for a in leaves(single).addresses]
    @test diagnose(single).electron_external_heat.last_supply == 3h / 4 * 3 // 4
end

@testset "Conduction between two layers" begin
    # Heat starts in the lower x layer. Each cell has the width 1 and meets the other layer at
    # an interior face and at the periodic seam. All its other neighbours have its temperature.
    lower = [first(cell) == 1 for (_, cell) in yee_mesh().addresses]
    layers(dt; options...) =
        heat_density(advanced(at_rest(; dt, electron_heat = Q.(lower), options...)))
    layered(a, b) = [low ? a : b for low in lower]
    # The half cells have the resistances 1/2 and 1/6, so a face passes (1/4)/(2/3) = 3/8.
    regional = [low ? (1, 0, 0) : (3, 0, 0) for low in lower]
    @test layers(1 / 4; electron_diffusivity = regional) == layered(1 // 4, 3 // 4)
    # The mean temperature at a face is the reference 1/2, so each face passes 1/16. The cap of
    # 1/2 halves that. With resistances in series, a cold cell insulates.
    law = (reference_temperature = 1 // 2, reference_diffusivity = 1, maximum_diffusivity = 1)
    warm = (; law..., discretization = :face_temperature)
    @test layers(1 / 16; electron_diffusivity = warm) == layered(7 // 8, 1 // 8)
    capped = layers(1 / 16; electron_diffusivity = warm, electron_heat_flux_cap = 1 / 2)
    @test capped == layered(15 // 16, 1 // 16)
    @test layers(1 / 16; electron_diffusivity = law) == layered(1, 0)
end

@testset "Conduction along a direction" begin
    # Cells with the sides 1, 1/2 and 1, and heat in the column (2, 2). Each law conducts along
    # (1, s/2), which leads to the next cell on one diagonal. That cell and the one on the other
    # side get 1/8 each. The cap allows half of it.
    mesh = CartesianAMRHierarchy((4, 4, 2), (4.0, 2.0, 2.0); periodic = true)
    coupling = AdaptiveYeeCoupling(mesh)
    columns = [cell[1:2] for (_, cell) in mesh.addresses]
    function conducted(law, magnetic, cap)
        diffusion = H._ayhym_heat_diffusion(mesh, 1 / 8, law, H._ayhym_heat_flux_cap(cap))
        energy = mesh.volumes .* (columns .== Ref((2, 2)))
        transfer = H._ayhym_diffuse_heat!(energy, diffusion, coupling, magnetic)
        @test iszero(sum(transfer))
        return energy ./ mesh.volumes
    end
    spitzer = (reference_temperature = 1 // 2, reference_diffusivity = 5 // 4)
    spitzer = (; spitzer..., maximum_diffusivity = 5 // 4)
    for s in (1, -1)
        tensor = (tensor = ((1, s // 2, 0), (s // 2, 1 // 4, 0), (0, 0, 0)), displacement = 1)
        aligned = [(parallel_diffusivity = law, displacement = 1) for law in (5 // 4, spitzer)]
        magnetic = flux(coupling.topology, Returns((1.0, s / 2, 0.0)))
        for law in (tensor, aligned...), (cap, moved) in ((nothing, 1 // 8), (1 / 2, 1 // 16))
            expected = map(columns) do c
                c == (2, 2) ? 1 - 2moved : c in ((1, 2 - s), (3, 2 + s)) ? moved : 0 // 1
            end
            @test conducted(law, magnetic, cap) == expected
        end
        # Without a magnetic field there is no direction.
        @test conducted(aligned[1], 0 * magnetic, nothing) == (columns .== Ref((2, 2)))
    end
end

# The heat after one interval h in which small leaves take two steps and large leaves one. A
# face passes the difference of the densities over the distance of the centres, at most the cap.
function two_level(mesh, density, h, cap)
    small = [level == 1 for (level, _) in mesh.addresses]
    width(leaf, d) = mesh.upper[leaf][d] - mesh.lower[leaf][d]
    function passed(held, second)
        gain = zeros(Q, length(held))
        for face in Iterators.flatten((mesh.faces, mesh.seams))
            l, r, d = face.left, face.right, face.axis
            halved = l != 0 && r != 0 && (small[l] || small[r])
            (l == 0 || r == 0 || second && !halved) && continue
            distance = (width(l, d) + width(r, d)) / 2
            rate = clamp((held[l] - held[r]) / distance, -cap, cap)
            amount = rate * face.area * h / (halved ? 2 : 1)
            gain[l] -= amount
            gain[r] += amount
        end
        return gain ./ mesh.volumes
    end
    start = passed(density, false)
    return density + start + passed(density + small .* start, true)
end

@testset "Tangential heat gradients on rectangular face tiles" begin
    law(coefficient) = (; coefficient, reconstruction = :limited_linear)
    for T in (Float32, Float64), d = 1:3
        mesh = yee_mesh(CORNER; T)
        # An affine profile along both tangents of each coarse face, with
        # turning points on coarse cell boundaries. Its normal flux is zero.
        profile = map(mesh.lower, mesh.upper) do lo, hi
            value = zero(Q)
            for j in (mod1(d + 1, 3), mod1(d + 2, 3))
                x = (lo[j] + hi[j]) / (2 * Q(BOX[j]))
                value += j * min(x, 1 - x)
            end
            value
        end
        axis = ntuple(j -> Int(j == d), 3)
        diffusion = H._ayhym_heat_diffusion(mesh, T(STEP), law(axis), nothing)
        energy = profile .* mesh.volumes
        @test all(iszero, H._ayhym_diffuse_heat!(energy, diffusion, nothing, nothing))
        @test energy == profile .* mesh.volumes
    end

    # The two x planes of the refined cell touch the same coarse cell
    # through the interior and the periodic seam. The four fine values
    # are 0, 1/4, 3/4 and 1 on each plane. Across a tile of area 3/16
    # the normal distance is 3/4. Only the two hot tiles give up heat,
    # each with a limited jump of 1/4.
    mesh = yee_mesh(CORNER)
    density = map(mesh.addresses) do (level, (_, y, z))
        level == 0 ? Q(3, 8) : Q(y - 1 + 3 * (z - 1), 4)
    end
    for (cap, amount) in ((nothing, Q(STEP) / 16), (1 // 6, Q(STEP) / 32))
        model = at_rest(;
            mesh,
            electron_heat = density,
            electron_diffusivity = law((1, 0, 0)),
            electron_heat_flux_cap = cap,
        )
        result = diagnose(step!(model))
        expected = map(mesh.addresses, density) do address, temperature
            address == (0, (2, 1, 1)) && return 4 * amount
            temperature > 1 // 2 ? -amount : zero(Q)
        end
        @test result.electron_diffusion == expected
        @test minimum(result.electron_heat.energy) == 0
        @test sum(result.electron_heat.energy) == sum(density .* mesh.volumes)
    end
    # A step admitted on the uniform grid violates the refined x bound.
    flat = at_rest(; electron_heat = 1, electron_diffusivity = law((1, 0, 0)), dt = 1 / 4)
    check_rejected(() -> regrid!(flat, mesh), "positivity limit", flat)
    @test all(iszero, diagnose(step!(flat)).electron_diffusion)
end

@testset "Substeps in refined cells" begin
    mesh, h = yee_mesh(CORNER), 1 / 32
    density = [Q(mod(7i, 11), 3) for i in eachindex(mesh.addresses)]
    options = (; electron_heat = density, dt = h, electron_diffusion_substeps = :level)
    # The model keeps 106 bits of each energy.
    for (cap, limit) in ((nothing, 10^3), (1, 1)), electron_diffusivity in (1, ones(Int, 15))
        laws = (; electron_diffusivity, electron_heat_flux_cap = cap)
        model = advanced(at_rest(; mesh, options..., laws...))
        @test maximum(abs, heat_density(model) - two_level(mesh, density, Q(h), limit)) <= 1e-30
        counts = [level == 1 ? 2 : 1 for (level, _) in mesh.addresses]
        @test diagnose(model).electron_diffusion_substeps == counts
    end

    # A small leaf passes at most its own heat. Along each axis it has a small and a large
    # neighbour, so this needs h*(5/3)*(4 + 16/9 + 16) <= 1, or twice that h with two substeps.
    build(dt, policy) = H._ayhym_heat_diffusion(mesh, dt, 1, nothing; substeps = policy)
    level = H._ayhym_heat_substep_policy(:level)
    @test build(27 // 980, nothing).substeps === nothing
    @test build(27 // 490, level).substeps.ticks == 2
    check_inputs(
        "exceeds the electron diffusion positivity limit" => () -> build(28 // 980, nothing),
        "positivity limit per substep" => () -> build(28 // 490, level),
    )

    # A new mesh changes the substeps, and without them its small cells may forbid the interval.
    flat = (; options..., electron_heat = density[1:8], electron_diffusivity = 1)
    model = at_rest(; flat...)
    @test diagnose(model).electron_diffusion_substeps == fill(1, 8)
    @test sum(diagnose(regrid!(model, mesh)).electron_diffusion_substeps) == 23
    single = at_rest(; flat..., electron_diffusion_substeps = nothing)
    check_rejected(() -> regrid!(single, mesh), "positivity limit", single)
end

@testset "Substeps everywhere repeat shorter steps, with the cap $cap" for cap in (nothing, 1 / 2)
    density = [Q(mod(7i, 11), 3) for i = 1:8]
    laws = (electron_diffusivity = (1, 1 // 2, 1), electron_heat_flux_cap = cap)
    build(dt; options...) = at_rest(; electron_heat = density, laws..., dt, options...)
    @test_throws "positivity limit" build(1 / 8)
    short = advanced(build(1 / 32), 3)
    for electron_diffusion_substeps in (3, (base = 3, per_level = true))
        model = advanced(build(3 / 32; electron_diffusion_substeps))
        @test maximum(abs, heat_density(model) - heat_density(short)) <= 1e-30
    end
end

@testset "Conduction between the nodes of an adiabatic plasma" begin
    # The electron number N = 3 is the same at all eight nodes of volume V = 3/4. The entropies
    # S = 3 and 6 give the temperatures S^2/(2VN) = 2 and 8 on the two x planes. Every cell has
    # half its weight on each plane, so half of the conductance of the 24 faces joins them,
    # which is kappa*h*V*(1/w_x^2 + 1/w_y^2 + 1/w_z^2)*4 = 49/3*kappa*h.
    x = [Q(vertex[1]) for vertex in AdaptiveYeeTopology(yee_mesh()).vertices]
    tracer = [iszero(a) ? 3 : 6 for a in x]
    options = (electron_entropy = tracer, electron_diffusivity = 1 // 16)
    state = diagnose(advanced(yee(UNIFORM, RESTING[2:2], PATH; options...)))
    flow, conduction = state.electron_adiabatic, state.electron_adiabatic_conduction
    @test flow.entropy_after == tracer && all(==(3), flow.number_after)
    heat = Q(49 // 3) / 16 * Q(STEP) * 6
    @test sum(conduction.nodal_heat[iszero.(x)]) == heat == -sum(conduction.nodal_heat[x.>0])
    @test isapprox(conduction.entropy_production, heat * 6 // 16; rtol = 1e-30)
    stored = (conduction.entropy_after .^ 2 - tracer .^ 2) / (3 // 2)
    @test maximum(abs, stored - conduction.nodal_heat) <= 1e-28

    # Each of the eight nodes belongs to every cell. Of the incident weight
    # 2V Σ 1/w² = 49/6 per unit κh, one eighth returns to the same node.
    # Equality with N = 3 must reject the whole step.
    limit = 3 / (Q(STEP) * (49 // 6) * (7 // 8))
    model = yee(UNIFORM, RESTING[2:2], PATH; options..., electron_diffusivity = limit)
    check_rejected(() -> step!(model), "exceeds its nodal capacity bound", model)
end

@testset "Two temperature harmonics in a stationary background" begin
    # Four x planes give cos(πx/2) exactly. With volume 3/4 and number 3,
    # S = 6 + 3c gives temperature 9 + 8c + (2c² - 1).
    mesh = CartesianAMRHierarchy((4, 2, 2), (4.0, 3.0, 1.0); periodic = true)
    wave = [(1, 0, -1, 0)[1+Int(v[1])] for v in AdaptiveYeeTopology(mesh).vertices]
    tracer = [6 + 3c for c in wave]
    options = (electron_entropy = tracer, electron_diffusivity = 1 // 16)
    model = yee(Returns((0, 0, 0)), RESTING[1:0], PATH; mesh, atol = 0, options...)
    state = diagnose(step!(model))
    @test state.receipt.iterations == state.receipt.coupled_evaluations == 2
    @test any(!iszero, state.electric) && all(iszero, state.magnetic)
    @test state.electron_adiabatic.entropy_after == tracer
    # At phase π/2 the two x neighbours cancel and the two corner averages
    # halve each transverse contribution. At phase π all incoming averages vanish.
    # For widths (1, 3/2, 1/2) and density 4 the rates per unit conductivity
    # are (2/4)(1 + (4/9 + 4)/2) and (2/4)(1 + 4/9 + 4).
    first_rate, second_rate = 29 // 18, 49 // 18
    scale = 3 * Q(STEP) * options.electron_diffusivity
    expected = [-scale * (8first_rate * c + second_rate * (2c^2 - 1)) for c in wave]
    heat = state.electron_adiabatic_conduction
    @test heat.nodal_heat == expected
    @test heat.energy_after == sum(abs2, heat.entropy_after) / (3 // 2)
end

@testset "Refused input" begin
    law(electron_diffusivity; options...) =
        () -> at_rest(; electron_heat = 1, electron_diffusivity, options...)
    substeps(value, electron_diffusivity = 1) =
        law(electron_diffusivity; electron_diffusion_substeps = value)
    source(; options...) = () -> at_rest(; electron_heat = 1, options...)
    entropy(; options...) = () -> at_rest(PATH; electron_entropy = ones(8), options...)
    row, zero_row = (1, 0, 0), (0, 0, 0)
    unit = (row, (0, 1, 0), (0, 0, 1))
    tensor(rows, displacement = 1 / 4) = law((; tensor = rows, displacement))
    aligned(parallel_diffusivity, displacement = 1 / 4) =
        law((; parallel_diffusivity, displacement))
    spitzer = (reference_temperature = 1, reference_diffusivity = 1 / 2, maximum_diffusivity = 1)
    check_inputs(
        "electron heat density must be nonnegative" => law(1; electron_heat = -1),
        "requires resistivity, diffusion or external power" => source(),
        "electron diffusion requires an electron heat reservoir" => law(1; electron_heat = nothing),
        "external power requires an electron heat reservoir" =>
            source(; electron_heat = nothing, electron_heat_power_density = 1),
        "diffusivity must be finite and nonnegative" => law(-1),
        "diffusivity must be finite and nonnegative" => law((1, Inf, 1)),
        "reconstruction=:limited_linear" => law((coefficient = 1, reconstruction = :unknown)),
        "reconstruction=:limited_linear" =>
            law((coefficient = 1, reconstruction = :limited_linear, extra = 1)),
        "scalar or Cartesian triple" => law((coefficient = [1], reconstruction = :limited_linear)),
        "requires nonzero diffusivity" =>
            law((coefficient = (0, 0, 0), reconstruction = :limited_linear)),
        "finite and nonnegative" => law((coefficient = -1, reconstruction = :limited_linear)),
        "finite and nonnegative" =>
            law((coefficient = (1, NaN, 1), reconstruction = :limited_linear)),
        "require a fixed face diffusivity" =>
            substeps(2, (coefficient = 1, reconstruction = :limited_linear)),
        "one value per leaf" => law(ones(3)),
        "requires a scalar or a Cartesian triple" => law(fill((1, 2), 8)),
        "exceeds the electron diffusion positivity limit" => law(8),
        "cap must be finite and positive" => law(1; electron_heat_flux_cap = 0),
        "cap requires nonzero electron diffusivity" => law(0; electron_heat_flux_cap = 1),
        "requires reference and maximum values" => law((; reference_temperature = 1)),
        "must be :cell_resistance or" => law((; spitzer..., discretization = :nodes)),
        "reference_temperature must be finite and positive" =>
            law((; spitzer..., reference_temperature = 0)),
        "maximum diffusivity is below" => law((; spitzer..., maximum_diffusivity = 1 / 4)),
        "requires tensor and displacement" => law((; tensor = unit)),
        "requires three finite rows" => tensor((row, zero_row)),
        "tensor heat displacement must be finite" => tensor(unit, 0),
        "tensor must be symmetric" => tensor(((1, 1, 0), (0, 1, 0), zero_row)),
        "positive semidefinite" => tensor(((1, 2, 0), (2, 1, 0), zero_row)),
        "positive semidefinite" => tensor(((0, 1, 0), (1, 1, 0), zero_row)),
        "tensor heat displacement exceeds half" => tensor(unit, 5 / 8),
        "requires parallel_diffusivity and displacement" => law((; parallel_diffusivity = 1)),
        "aligned Spitzer heat requires" => aligned((; reference_temperature = 1)),
        "parallel diffusivity must be finite and positive" => aligned(0),
        "field-aligned heat displacement must be finite" => aligned(1, -1),
        "field-aligned heat displacement exceeds half" => aligned(1, 5 / 8),
        "the field-aligned electron diffusion positivity limit" => () -> step!(aligned(8)()),
        "require only base and per_level" => substeps((; base = 2)),
        "need an integer, :level or a policy" => substeps(true),
        "base must be a positive Int" => substeps(0),
        "base must be a positive Int" => substeps((base = true, per_level = false)),
        "base must be a positive Int" => substeps((base = big(2)^70, per_level = false)),
        "per_level must be a Bool" => substeps((base = 2, per_level = 1)),
        "require nonzero electron diffusivity" => substeps(2, zeros(8)),
        "require a fixed face diffusivity" => substeps(2, spitzer),
        "require a fixed face diffusivity" => substeps(2, (; tensor = unit, displacement = 1 / 4)),
        "uncapped single pass" => entropy(; electron_diffusivity = 1, electron_heat_flux_cap = 1),
        "requires a scalar conductivity" => entropy(; electron_diffusivity = row),
        "exceeds its nodal capacity bound" => () -> step!(entropy(; electron_diffusivity = 64)()),
        "must be finite and nonnegative" => source(; electron_heat_power_density = -1),
        "must use the base grid" => source(; electron_heat_power_density = ones(3, 2, 2)),
        "envelope requires a power density" => source(; electron_heat_envelope = PULSE),
        "gains must be nonnegative" => source(;
            electron_heat_power_density = 1,
            electron_heat_envelope = (; PULSE..., gains = (0, -1, 0)),
        ),
        "nonempty tuple or vector" => source(; electron_heat_sources = ()),
        "expects power_density and optional envelope" =>
            source(; electron_heat_sources = ((; power = 1),)),
        "needs a scalar or 3D base-cell array" =>
            source(; electron_heat_sources = ((; power_density = ones(2)),)),
        "sources and single-source keywords are exclusive" => source(;
            electron_heat_power_density = 1,
            electron_heat_sources = ((; power_density = 1),),
        ),
    )
end
