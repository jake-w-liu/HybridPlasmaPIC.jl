# Complete steps of kinetic ions, electrons without mass and the field on an adaptive Yee mesh.
include("support/adaptive_yee_hybrid.jl")

# The field equations hold to 1e-8 on each of the 24 edges and faces. With fields near one, the
# energy then holds to this value.
const BUDGET = 5e-7

# Each cell consists of 24 equal tetrahedra that join its centre, a face centre and an edge of
# that face. One ion on each centroid at half time integrates linear functions exactly.
function uniform_flow(v)
    offsets = [
        ntuple(k -> k == d ? 3s / 8 : k == t ? r / 4 : 0.0, 3) for d = 1:3 for t = 1:3 for
        s in (-1, 1) for r in (-1, 1) if t != d
    ]
    cells = vec(collect(Iterators.product(0:1, 0:1, 0:1)))
    q = DENSITY * prod(SIDES) / 24
    place(cell, offset) = (cell .+ 0.5 .+ offset) .* SIDES .- v .* (STEP / 2)
    return [ion(place(cell, offset), v; q) for cell in cells for offset in offsets]
end

function direct(field, ions, density = PATH; mesh = yee_mesh(), other = mesh, dt = STEP, options...)
    operator, coupling = AdaptiveYeeHallInduction(mesh), AdaptiveYeeCoupling(other)
    limits = (edge_atol = 1e-8, face_atol = 1e-8, position_atol = 1e-12, velocity_atol = 1e-12)
    limits = (; limits..., max_iterations = 40, max_orbit_iterations = 40)
    b = flux(operator.topology, field)
    return adaptive_yee_hybrid_step(operator, coupling, b, ions, density, dt; limits..., options...)
end

@testset "A uniform flow keeps its motional field" begin
    v, topology = (0.25, 0.125, -0.125), AdaptiveYeeTopology(yee_mesh())
    ions = uniform_flow(v)
    state = diagnose(advanced(yee(UNIFORM, ions)))
    # A residual of 1e-8 leaves at most twice that error in the field E = B x v.
    E = along(topology, cross(collect(UNIFORM(0)), collect(v)))
    @test maximum(abs, state.electric - E) <= 2e-8
    @test maximum(abs, state.magnetic - flux(topology, UNIFORM)) <= 2e-9
    @test maximum(p -> maximum(abs, p.velocity .- v), state.ions) <= 1e-9
end

@testset "Friction in one layer heats its electrons" begin
    topology = AdaptiveYeeTopology(yee_mesh())
    lower = [first(cell) == 1 for (_, cell) in topology.addresses]
    build(; options...) =
        yee(shear, STREAMS; resistivity = lower .// 16, electron_heat = 0, options...)
    state = diagnose(advanced(build()))
    change = Q(STEP) * adaptive_yee_curl(topology, state.electric)
    @test state.magnetic == flux(topology, shear) - change
    heat, work = state.electron_heat.energy, kinetic(state.ions) - kinetic(STREAMS)
    @test abs(state.receipt.magnetic_energy_change + work + sum(heat)) <= BUDGET
    @test sum(heat) > 1e-4 && abs(work) > 1e-5
    @test all(>(0), heat[lower]) && all(iszero, heat[.!lower])

    # An external source adds its heat and leaves the fields and ions alone.
    both = diagnose(advanced(build(; electron_heat_power_density = 1 // 8)))
    @test both.magnetic == state.magnetic && both.ions == state.ions
    @test both.electron_heat.energy == heat .+ Q(STEP) / 8 * prod(Q.(SIDES))

    stalled = build(; max_iterations = 1)
    check_rejected(() -> step!(stalled), "did not converge within its iteration limit", stalled)
end

@testset "Barotropic electrons push ions down the density gradient" begin
    # One ion at rest in each cell of the lower z layer has a charge 4 and the height 11/16 of
    # its cell of volume 3/4. The node planes get the densities 4 + 5/3 and 4 + 11/3.
    kappa, ions = 1 // 4, lattice(Returns((0.0, 0.0, 0.0)))[1:4]
    along_x = Returns((1.0, 0.0, 0.0))
    model = advanced(yee(along_x, ions, PATH; electron_pressure = kappa))
    state = diagnose(model; electron_flow = true)
    pressure, gain = state.electron_pressure, kinetic(state.ions)
    @test pressure.energy_before == kappa / 2 * 3 * (Q(17 // 3)^2 + Q(23 // 3)^2)
    @test pressure.ion_work == -pressure.energy_change > 0
    # The field -kappa*dn/dz = -1 is uniform in the cell. The motion of the ions during the step
    # changes it by 7e-4, and the magnetic force turns the velocity by less.
    @test maximum(p -> abs(p.velocity[3] / STEP + 1), state.ions) <= 2e-3
    @test abs(gain + state.receipt.magnetic_energy_change + pressure.energy_change) <= BUDGET
    @test gain > 1e-4

    # A separate step returns the same state, and the electrons move as the ions demand.
    solved = direct(along_x, ions; electron_pressure = kappa, electron_flow = true)
    @test solved.magnetic == state.magnetic && solved.electric == state.electric
    @test solved.ions == state.ions
    flow = state.electron_flow
    @test isempty(differences(contents(solved.electron_flow), contents(flow)))
    @test sort(flow.number_before) == [fill(17 // 4, 4); fill(23 // 4, 4)]
    @test sum(flow.number_after) == 40 && iszero(sum(flow.work))
    # The field of a potential does no work on the current of the magnetic field.
    potential = [Q(mod(5i, 7), 8) for i = 1:8]
    probe = adaptive_yee_gradient(leaves(model) |> AdaptiveYeeTopology, potential)
    (; work) = diagnose(model; electron_work_field = probe).electron_flow
    @test work.ion == dot(potential, flow.number_after - flow.number_before) != 0
    @test work.electron == -work.ion && iszero(work.magnetic)

    # With an entropy S = a*N everywhere, the pressure follows the same law with kappa = a^2.
    tracer = flow.number_before / 2
    uniform = diagnose(advanced(yee(along_x, ions, PATH; electron_entropy = tracer)))
    velocity(state) = reinterpret(Float64, map(p -> p.velocity, state.ions))
    # Each field is within 2e-8 of the solution, on edges of length 1/2.
    @test maximum(abs, velocity(uniform) - velocity(state)) <= STEP * 8e-8
    ledger = uniform.electron_adiabatic
    @test ledger.entropy_after == ledger.number_after / 2 != tracer
end

@testset "Every part of the electron energy is booked, and its numbers stay short" begin
    # A source far below the mesh precision of the tracer must still be stored. Rounded transfers
    # keep all numbers within 1024 bits. Exact quotients pass 3000 bits after four steps.
    tracer, power = [Q(8 + i, 4) for i = 1:8], Q(1 // 2^50)
    options = (electron_heat_power_density = power, electron_diffusivity = 1 // 16)
    model = yee(shear, STREAMS, PATH; electron_entropy = tracer, options...)
    bits(x) = ndigits(numerator(x); base = 2) + ndigits(denominator(x); base = 2)
    for _ = 1:4
        opening = diagnose(model).electron_adiabatic_conduction
        state = diagnose(step!(model))
        flow, heater = state.electron_adiabatic, state.electron_adiabatic_heat
        conduction = state.electron_adiabatic_conduction
        @test flow.entropy_before == opening.entropy_after != flow.entropy_after
        @test sum(flow.entropy_after) == sum(flow.entropy_before)
        @test flow.energy_before == opening.energy_after
        @test heater.energy_before == flow.energy_after
        @test conduction.energy_before == heater.energy_after
        change = kinetic(state.ions) + state.receipt.magnetic_energy_change + flow.energy_change
        change -= state.receipt.kinetic_before
        @test abs(change) <= BUDGET
        @test sum(heater.leaf_heat) == sum(heater.nodal_heat) == 6 * Q(STEP) * power
        @test iszero(sum(conduction.nodal_heat)) && conduction.entropy_production > 0
        for part in (heater, conduction)
            @test abs(part.storage_rounding) <= Q(eps())^2 * part.energy_after
        end
        @test maximum(bits, conduction.entropy_after) <= 1024
    end
    before = diagnose(model).electron_adiabatic_conduction.entropy_after
    after = diagnose(regrid!(model, yee_mesh(CORNER))).electron_adiabatic.entropy_after
    @test sum(after) == sum(before) && maximum(bits, after) <= 1024
end

@testset "Ions gyrate with half the interval in refined cells" begin
    # Charges this small leave the uniform field alone. Each interval turns the velocity by the
    # midpoint rule with q*B/m = 4, here as a complex number. The last ion starts just outside
    # the refined cell and soon enters it.
    light(x, u) = (position = x, velocity = (u, 0.0, 0.0), charge = 2.0^-38, mass = 2.0^-40)
    ions = [
        light((1.5, 2.25, 0.75), 1 / 16),
        light((0.25, 0.375, 0.125), 1 / 16),
        light((1 + 1 / 256, 1.125, 0.375), -1 / 16),
    ]
    h, along_z = 1 / 4, Returns((0.0, 0.0, 1.0))
    gyrating(ion_substeps) = yee(along_z, ions, PATH; mesh = yee_mesh(CORNER), dt = h, ion_substeps)
    @test_throws "exceeds ion_substeps" gyrating(1)
    for (cap, counts) in ((nothing, [1, 1, 1]), (2, [1, 2, 2]))
        state = diagnose(advanced(gyrating(cap)))
        errors = map(ions, state.ions, counts) do p, q, n
            v = [p.velocity[1] * ((1 - 2im * h / n) / (1 + 2im * h / n))^k for k = 0:n]
            drift = h / n * (sum(v) - (first(v) + last(v)) / 2)
            moved = q.position .- p.position .- (real(drift), imag(drift), 0)
            turned = q.velocity .- (real(last(v)), imag(last(v)), 0)
            maximum(abs, (moved..., turned...))
        end
        # A field error of 2e-8 on an edge of length 1/4 shifts a velocity by 4*h*8e-8.
        @test maximum(errors) <= 8e-8
        cap === nothing || @test state.ion_substeps == (; counts, durations = [h; fill(h / 2, 4)])
    end
end

@testset "A new mesh keeps the plasma" begin
    # The refined cell ends at x = 1, which the neutral ion crosses in the next step.
    start, refined = (1 - 1 / 256, 0.5, 0.375), yee_mesh(CORNER)
    ions = [RESTING[1], ion(start, (1.0, 0.0, 0.0); q = 0.0)]
    model = yee(UNIFORM, ions, PATH)
    @test regrid!(model, yee_mesh()) === model && !haskey(diagnose(model), :last_regrid)
    @test iszero(diagnose(regrid!(model, refined)).mesh_work)
    state, topology = diagnose(advanced(model)), AdaptiveYeeTopology(refined)
    @test state.magnetic == flux(topology, UNIFORM) && all(iszero, state.electric)
    @test state.ions == [ions[1], ion(start .+ (STEP, 0, 0), (1.0, 0.0, 0.0); q = 0.0)]
    @test dot(state.ion_charge_density, topology.cell_volumes) == DENSITY * 6 + 4
    check_rejected(
        () -> regrid!(model, CartesianAMRHierarchy((2, 2, 2), (2.0, 3.0, 2.0); periodic = true)),
        "must preserve domain and base",
        model,
    )

    # Values of the leaves pass to the parts of a leaf, and parts that merge give their mean.
    profile = [Q(2 + mod(i, 3)) for i in eachindex(refined.addresses)]
    inside = [level == 1 for (level, _) in refined.addresses]
    coarse = map(yee_mesh().addresses) do address
        k = findfirst(==(address), refined.addresses)
        k === nothing ? sum(profile[inside]) / 8 : profile[k]
    end
    spread = [
        coarse[findfirst(==((0, level == 1 ? (1, 1, 1) : cell)), yee_mesh().addresses)] for
        (level, cell) in refined.addresses
    ]
    @test sum(profile[inside]) / 8 != profile[findfirst(inside)]
    neutral, density = RESTING[2:2], AdaptiveYeePathIonDensity(profile)
    model = yee(UNIFORM, neutral, density; mesh = refined, resistivity = profile)
    for (mesh, expected) in ((yee_mesh(), coarse), (refined, spread))
        regrid!(model, mesh)
        @test diagnose(model).ion_charge_density == expected
        @test model._state[].operator._resistivity == expected
    end
end

@testset "Refused input" begin
    build(density = PATH; ions = RESTING, options...) = yee(UNIFORM, ions, density; options...)
    changed(; entries...) = [merge(RESTING[1], (; entries...))]
    model, tracer, walls = build(4), ones(8), yee_mesh(; periodic = false)
    heated = (electron_heat = 1, electron_diffusivity = 1)
    step(; options...) = direct(UNIFORM, RESTING; options...)
    check_inputs(
        "all axes to be periodic" => () -> yee(Returns((0, 0, 0)), RESTING; mesh = walls),
        "finite nonnegative dt" => () -> build(; dt = -1),
        "finite nonnegative dt" => () -> build(; dt = NaN),
        "outside represented range" => () -> build(; dt = 1 // big(10)^400),
        "requires positive fixed dt" => () -> build(; dt = 0),
        "strictly positive ion charge density" => () -> build(0),
        "requires a positive background" => () -> AdaptiveYeePathIonDensity(0),
        "positive total leaf density" => () -> build(; ions = changed(; charge = -100.0)),
        "finite nonnegative tolerances" => () -> build(; atol = -1),
        "iteration limits must be in" => () -> build(; max_iterations = 0),
        "iteration limits must be in" => () -> build(; max_orbit_iterations = typemax(Int)),
        "named mesh-precision ion records" => () -> build(; ions = changed(; mass = 1.0f0)),
        "finite state and positive mass" => () -> build(; ions = changed(; mass = 0.0)),
        "finite state and positive mass" => () -> build(; ions = changed(; charge = NaN)),
        "finite nonnegative coefficient" => () -> build(; electron_pressure = -1),
        "requires ideal Hall" => () -> build(; electron_pressure = 1, resistivity = 1),
        "barotropic pressure requires path" => () -> build(4; electron_pressure = 1),
        "uses its own electron energy" => () -> build(; electron_pressure = 1, heated...),
        "adiabatic pressure requires path" => () -> build(4; electron_entropy = tracer),
        "positive nodal entropy tracer" => () -> build(; electron_entropy = 0 * tracer),
        "requires its own electron reservoir" =>
            () -> build(; electron_entropy = tracer, electron_heat = 1, resistivity = 1),
        "local ions require path ion density" => () -> build(4; ion_substeps = 1),
        "exactly represented finest duration" =>
            () -> build(; ion_substeps = 2, mesh = yee_mesh(CORNER), dt = nextfloat(0.0)),
        "mutually exclusive" => () -> step(; electron_pressure = 1, electron_entropy = tracer),
        "leaf Joule work requires resistivity" => () -> step(; leaf_joule_work = true),
        "requires matching complexes" => () -> step(; other = yee_mesh(CORNER)),
        "electron flow requires path" => () -> direct(UNIFORM, RESTING, 4; electron_flow = true),
        "electron flow requires path" => () -> diagnose(model; electron_flow = true),
    )
    check_rejected(() -> step!(model, 2STEP), "requires its configured fixed dt", model)
    @test diagnose(step!(model, 0)).step == 0
    model._busy[] = true
    refine(model) = regrid!(model, yee_mesh(CORNER))
    for operation in (step!, diagnose, refine, model -> save_checkpoint("", model))
        @test_throws "already has an active operation" operation(model)
    end
end
