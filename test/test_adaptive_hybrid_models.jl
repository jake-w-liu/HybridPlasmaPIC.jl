module TestAdaptiveHybridModels
using HybridPlasmaPIC, Test
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

# Structural equality, since `isequal` compares receipt structs by identity.
function same(a, b)
    typeof(a) === typeof(b) || return false
    a isa Union{Number,Symbol,AbstractString,Nothing,Type} && return isequal(a, b)
    a isa AbstractArray && return axes(a) == axes(b) && all(splat(same), zip(a, b))
    return all(i -> same(getfield(a, i), getfield(b, i)), 1:fieldcount(typeof(a)))
end

# Fresh models loaded from either format must continue bit for bit.
function continues(restored, archived, model)
    mktempdir() do dir
        save_checkpoint(joinpath(dir, "raw"), model)
        archive_run(joinpath(dir, "archive"), model; rng_seed = 5)
        load_checkpoint!(restored, joinpath(dir, "raw"))
        load_archive!(archived, joinpath(dir, "archive"))
    end
    @test same(snapshot(archived), snapshot(model))
    step!(restored)
    step!(model)
    @test same(snapshot(restored), snapshot(model))
end

# One ion and one electron gyrocentre on a box of length 4.
gyro_mesh(n, refinements = ()) =
    CartesianAMRHierarchy((n, n, n), (4.0, 4.0, 4.0), refinements; periodic = true)
function gyrokinetic(mesh, electron; mu = 1 / 64)
    populations = [GyrocentreSet{Float64}(1; q, m) for (q, m) in ((1, 4), (-1, 1))]
    for (p, x) in zip(populations, ((0.5, 0.5, 0.5), electron))
        foreach(fill!, p.X, x)
        fill!(p.mu, mu)
    end
    options = (B0 = 2, permittivity = 1, dt = 1 / 16, nring = 8, rtol = 1e-10)
    return AdaptiveSlabGyrokineticPIC(mesh, populations; options...)
end
markers(model) = [only.((p.X..., p.vpar)) for p in model.owners]
function snapshot(model::AdaptiveSlabGyrokineticPIC)
    d = slab_gyrokinetic_diagnostics(model)
    return (markers(model), d.time, d.step, d.phi, d.energy, d.kinetic, d.mesh_work, d.last_work)
end
snapshot(model::AdaptiveYeeHybridPIC) = H._checkpoint_state(model)

@testset "Gyrocentres drift with E x B and refine without changing the model" begin
    model = gyrokinetic(gyro_mesh(4), (1.5, 0.5, 1.5); mu = 0)
    # Field at both markers from a dense NumPy solve of the Q1 equations with
    # permittivity 1 + n*m/B0^2 = 1 + 5/256 across B0 and 1 along it.
    E, h = (0.026819923371647, 0.0, 0.027230415860735), 1 / 16
    @test maximum(abs, Float64.(composite_electric_field(model, (0.5, 0.5, 0.5))) .- E) <= 1e-9
    step!(model)
    # dX/dt = (E_y, -E_x)/B0 for both charges and dv/dt = q*E_z/m. The same port
    # gives relative O(h^2) errors of 4e-5 in y and 1.1e-4 in v over this step.
    for p in model.owners
        @test isapprox(p.X[2][1] - 0.5, -h * E[1] / 2; rtol = 2e-4)
        @test isapprox(p.vpar[1], h * p.q / p.m * E[3]; rtol = 2e-4)
    end
    before = snapshot(model)
    @test_throws "configured fixed interval" step!(model, h / 2)
    @test same(snapshot(model), before)

    # A fully refined 2^3 base is the uniform 4^3 mesh. A Gauss residual of 1e-10
    # changes E by less than 2e-10, which acts for 1/8 time unit at rates up to 1.
    far = (2.5, 0.5, 2.5)
    everywhere = Tuple((0, (i, j, k)) for k = 1:2 for j = 1:2 for i = 1:2)
    fine, uniform = gyrokinetic(gyro_mesh(2, everywhere), far), gyrokinetic(gyro_mesh(4), far)
    foreach(_ -> (step!(fine); step!(uniform)), 1:2)
    for (a, b) in zip(markers(fine), markers(uniform))
        @test maximum(abs, a .- b) <= 1e-10
    end

    # After a regrid the step must equal one from a model built on the new mesh.
    coarse() = gyrokinetic(gyro_mesh(2), far)
    corner = gyro_mesh(2, ((0, (1, 1, 1)),))
    model, fresh = coarse(), gyrokinetic(corner, far)
    step!(model)
    moved = markers(model)
    regrid!(model, corner)
    @test markers(model) == moved
    @test iszero(slab_gyrokinetic_diagnostics(model).last_regrid.work.interpolation_work)
    for (p, x) in zip(fresh.owners, moved)
        foreach(fill!, (p.X..., p.vpar), x)
    end
    init!(fresh)
    step!(fresh)
    continues(coarse(), coarse(), model)
    @test markers(model) == markers(fresh)

    # Each marker gives its base cell four times the mean density.
    adapt!(model; refine_threshold = 2, coarsen_threshold = 1 / 2, max_level = 1, buffer = 0)
    refined = slab_gyrokinetic_diagnostics(model).mesh.refinements
    @test Set(refined) == Set(((0, (1, 1, 1)), (0, (2, 1, 2))))
end

const DENSITY, YEE_DT = 4, 1 / 64
ion(x, v; q = 4.0) = (position = x, velocity = v, charge = q, mass = 4.0)
yee_mesh(refinements = ()) =
    CartesianAMRHierarchy((2, 2, 2), (2.0, 2.0, 2.0), refinements; periodic = true)
function flux(topology, field)
    return map(topology.faces) do face
        area = prod(face.upper[d] - face.lower[d] for d = 1:3 if d != face.axis)
        return Q(field(face.lower)[face.axis]) * area
    end
end
function yee(field, ions, density = DENSITY; mesh = yee_mesh(), max_iterations = 40, kwargs...)
    magnetic = flux(AdaptiveYeeTopology(mesh), field)
    fields = (dt = YEE_DT, edge_atol = 1e-8, face_atol = 1e-8, max_iterations)
    orbits = (position_atol = 1e-12, velocity_atol = 1e-12, max_orbit_iterations = 40)
    return AdaptiveYeeHybridPIC(mesh, magnetic, ions, density; fields..., orbits..., kwargs...)
end
# One ion per cell at a common offset.
lattice(velocity) =
    [ion((i + 0.25, j + 0.375, k + 0.6875), velocity(i)) for k = 0:1 for j = 0:1 for i = 0:1]
# Each cell is 24 equal tetrahedra: a face centre, the cell centre and one face edge.
# One ion per tetrahedron, on its centroid at half time, integrates the linear
# edge functions exactly, so the deposited current is uniform.
function uniform_flow(v, density)
    signs = Iterators.product((-1, 1), (-1, 1))
    offsets = [
        ntuple(k -> k == d ? 3s / 8 : k == t ? r / 4 : 0.0, 3) for d = 1:3 for t = 1:3 for
        (s, r) in signs if t != d
    ]
    return [
        ion((i, j, k) .+ 0.5 .+ offset .- v .* (YEE_DT / 2), v; q = density / 24) for k = 0:1 for
        j = 0:1 for i = 0:1 for offset in offsets
    ]
end
kinetic(ions) = sum(p -> Q(p.mass) * sum(v -> Q(v)^2, p.velocity) / 2, ions)

@testset "The adaptive Yee hybrid step keeps uniform flow and the energy budget" begin
    topology = AdaptiveYeeTopology(yee_mesh())
    B, v = (0.5, 0.25, 1.0), (0.25, 0.125, -0.125)
    E = (v[3] * B[2] - v[2] * B[3], v[1] * B[3] - v[3] * B[1], v[2] * B[1] - v[1] * B[2])
    # Uniform flow keeps E = -v x B exactly. An edge residual of 1e-8 leaves at most
    # twice that error in E, so 4*dt*2e-8 in a face flux and dt*2e-8 in a velocity.
    model = yee(_ -> B, uniform_flow(v, 3), 3)
    step!(model)
    state = adaptive_yee_hybrid_state(model)
    @test maximum(abs, state.electric .- [E[edge.axis] for edge in topology.edges]) <= 2e-8
    @test maximum(abs, state.magnetic .- flux(topology, _ -> B)) <= 2e-9
    @test all(p -> maximum(abs.(p.velocity .- v)) <= 1e-9, state.ions)

    # Sheared ions and field exchange energy with each other and heat electrons.
    field(x) = (1.0, iszero(x[1]) ? 0.25 : -0.25, 0.0)
    ions = lattice(i -> (0.0, iseven(i) ? 0.25 : -0.25, 0.0))
    build(; kwargs...) = yee(field, ions; resistivity = 1 / 16, electron_heat = 0, kwargs...)
    model = build()
    step!(model)
    state = adaptive_yee_hybrid_state(model)
    change = Q(YEE_DT) .* adaptive_yee_curl(topology, state.electric)
    @test state.magnetic == flux(topology, field) .- change
    heat, work = sum(state.electron_heat.energy), kinetic(state.ions) - kinetic(ions)
    # The field residual of 1e-8 times the summed flux and impulse, below ten.
    @test abs(state.receipt.magnetic_energy_change + work + heat) <= 1e-7
    @test heat > 1e-4 && abs(work) > 1e-5
    continues(build(), build(), model)

    # External heat adds to the Joule heat and leaves the fields and ions alone.
    warmed() = build(; electron_heat_power_density = 1 // 8)
    model = warmed()
    step!(model)
    both = adaptive_yee_hybrid_state(model)
    @test both.magnetic == state.magnetic && same(both.ions, state.ions)
    @test both.electron_heat.energy == state.electron_heat.energy .+ Q(YEE_DT) / 8
    continues(warmed(), warmed(), model)

    stalled = build(max_iterations = 1)
    before = snapshot(stalled)
    @test_throws "did not converge within its iteration limit" step!(stalled)
    @test same(snapshot(stalled), before)
end

@testset "Stored electron state keeps exact totals and a bounded length" begin
    field(x) = (1.0, iszero(x[1]) ? 0.25 : -0.25, 0.0)
    ions = lattice(i -> (0.0, iseven(i) ? 0.25 : -0.25, 0.0))
    path = AdaptiveYeePathIonDensity(DENSITY)
    digits2(x) = ndigits(numerator(x); base = 2) + ndigits(denominator(x); base = 2)
    # Two 53-bit factors and the spread of the edge transfers fit well inside 1024
    # bits. Unrounded quotients S/N pass 3000 bits within four steps on eight nodes.
    bounded(values) = maximum(digits2, values) <= 1024

    adiabatic(tracer; kwargs...) = yee(field, ions, path; electron_entropy = tracer, kwargs...)
    tracer = [Q(8 + i, 4) for i = 1:8]
    model = adiabatic(tracer)
    foreach(_ -> step!(model), 1:4)
    ledger = adaptive_yee_hybrid_state(model).electron_adiabatic
    @test sum(ledger.entropy_after) == sum(tracer)
    @test ledger.entropy_after != tracer && bounded(ledger.entropy_after)
    @test ledger.ion_work + ledger.magnetic_work == ledger.energy_before - ledger.energy_after
    continues(adiabatic(tracer), adiabatic(tracer), model)
    regrid!(model, yee_mesh(((0, (1, 1, 1)),)))
    remapped = adaptive_yee_hybrid_state(model).electron_adiabatic.entropy_after
    @test sum(remapped) == sum(tracer) && bounded(remapped)

    # A uniform specific tracer stays the same multiple of the electron number.
    number = adaptive_yee_hybrid_state(adiabatic(tracer)).electron_adiabatic.number_after
    model = adiabatic(3 // 2 .* number)
    foreach(_ -> step!(model), 1:2)
    ledger = adaptive_yee_hybrid_state(model).electron_adiabatic
    @test ledger.entropy_after == 3 // 2 .* ledger.number_after != 3 // 2 .* number

    # Heat far below the mesh precision of the tracer must still be stored, and
    # neither heating nor conduction may lose energy at that precision.
    power = 1 // 2^50
    heated() = adiabatic(tracer; electron_heat_power_density = power, electron_diffusivity = 1 // 8)
    model = heated()
    for _ = 1:2
        step!(model)
        state = adaptive_yee_hybrid_state(model)
        heater, conduction = state.electron_adiabatic_heat, state.electron_adiabatic_conduction
        @test sum(heater.leaf_heat) == 8 * Q(YEE_DT) * power
        @test iszero(sum(conduction.nodal_heat)) && conduction.entropy_production > 0
        for receipt in (heater, conduction)
            @test abs(receipt.storage_rounding) <= Q(eps(Float64))^2 * receipt.energy_after
        end
        @test bounded(conduction.entropy_after)
    end
    continues(heated(), heated(), model)

    # Heat flows between unequal leaves of unit volume without changing the total.
    law = (reference_temperature = 1, reference_diffusivity = 1, maximum_diffusivity = 2)
    heat = [Q(i, 3) for i = 1:8]
    spitzer() = yee(field, ions; electron_heat = heat, electron_diffusivity = law)
    model = spitzer()
    foreach(_ -> step!(model), 1:4)
    energy = adaptive_yee_hybrid_state(model).electron_heat.energy
    @test sum(energy) == sum(heat) && bounded(energy)
    @test 1 // 3 < minimum(energy) && maximum(energy) < 8 // 3
    continues(spitzer(), spitzer(), model)
end

@testset "Pulsed heat sources and conduction laws match closed forms" begin
    # A resting ion in uniform flux carries no current, so only the sources and
    # conduction act. Every leaf of the base mesh has unit volume.
    addresses(model) = model._state[].coupling.mesh.addresses
    base((level, cell)) = map(i -> ((i - 1) >> level) + 1, cell)
    rest = [ion((0.3125, 0.4375, 0.65625), (0.0, 0.0, 0.0))]
    at_rest(; field = (0.5, 0.25, 1.0), kwargs...) = yee(_ -> field, rest; kwargs...)
    function density(model)
        energy = adaptive_yee_hybrid_state(model).electron_heat.energy
        return energy ./ model._state[].coupling.mesh.volumes
    end

    # A triangular pulse over four steps has mean gains 1/4, 3/4, 3/4 and 1/4.
    h, heater = Q(YEE_DT), zeros(Int, 2, 2, 2)
    heater[1, 1, 1], heater[2, 1, 1] = 2, 1
    pulse = (times = (0.0, 2YEE_DT, 4YEE_DT), gains = (0, 1, 0))
    sources = ((power_density = 1 // 8,), (power_density = heater, envelope = pulse))
    pulsed(; kwargs...) = at_rest(; electron_heat = 0, electron_heat_sources = sources, kwargs...)
    function check(model, step, gain)
        expected = [step * h / 8 + heater[base(a)...] * h * gain for a in addresses(model)]
        supply = adaptive_yee_hybrid_state(model).electron_external_heat.cumulative_supply
        @test density(model) == expected && supply == step * h + 3h * gain
    end
    model = pulsed()
    for (step, gain) in enumerate((1 // 4, 1 // 1))
        step!(model)
        check(model, step, gain)
    end
    # Refining adds no heat, and the file holds the regrid that awaits a step.
    mesh = yee_mesh(((0, (1, 1, 1)),))
    regrid!(model, mesh)
    check(model, 2, 1 // 1)
    continues(pulsed(; mesh), pulsed(; mesh), model)
    check(model, 3, 7 // 4)
    step!(model)
    check(model, 4, 2 // 1)
    single = at_rest(;
        electron_heat = 0,
        electron_heat_power_density = heater,
        electron_heat_envelope = pulse,
    )
    step!(single)
    @test density(single) == [heater[base(a)...] * h / 4 for a in addresses(single)]

    # Heat starts in the lower x layer. Each leaf meets the other layer at one
    # interior face and one seam, and its other neighbours have its own temperature.
    lower = [first(cell) == 1 for (_, cell) in yee_mesh().addresses]
    function layers(dt; kwargs...)
        conducting = at_rest(; dt, electron_heat = Q.(lower), kwargs...)
        step!(conducting)
        return density(conducting)
    end
    layered(a, b) = [low ? a : b for low in lower]
    # Half-cell resistances 1/2 and 1/6 pass (1/4)/(2/3) = 3/8 through each face.
    regional = [low ? (1, 0, 0) : (3, 0, 0) for low in lower]
    @test layers(1 / 4; electron_diffusivity = regional) == layered(1 // 4, 3 // 4)
    # The mean face temperature is the reference 1/2, so each face passes 1/8 into
    # the cold layer. A cap of 1/2 halves that. A cold leaf insulates by default.
    law = (reference_temperature = 1 // 2, reference_diffusivity = 1, maximum_diffusivity = 1)
    warm = (; law..., discretization = :face_temperature)
    @test layers(1 / 8; electron_diffusivity = warm) == layered(3 // 4, 1 // 4)
    @test layers(1 / 8; electron_diffusivity = warm, electron_heat_flux_cap = 1 / 2) ==
          layered(7 // 8, 1 // 8)
    @test layers(1 / 8; electron_diffusivity = law) == layered(1, 0)

    # Both laws have the tensor ((1, s), (s, 1)) in x and y, along the field (1, s).
    # A hot column of unit cells gives 1/8 to each neighbour on that diagonal only.
    wide = CartesianAMRHierarchy((4, 4, 2), (4.0, 4.0, 2.0), (); periodic = true)
    columns = [cell[1:2] for (_, cell) in wide.addresses]
    parallel = (reference_temperature = 1 // 2, reference_diffusivity = 2, maximum_diffusivity = 2)
    for s in (1, -1), kind in (:tensor, 2, parallel)
        electron_diffusivity =
            kind === :tensor ? (tensor = ((1, s, 0), (s, 1, 0), (0, 0, 0)), displacement = 1) :
            (parallel_diffusivity = kind, displacement = 1)
        electron_heat = [Q(c == (2, 2)) for c in columns]
        options = (; mesh = wide, field = (1.0, s, 0.0), dt = 1 / 8, electron_heat)
        column(; kwargs...) = at_rest(; options..., electron_diffusivity, kwargs...)
        after(moved) =
            map(columns) do c
                c == (2, 2) ? 1 - 2moved : c in ((1, 2 - s), (3, 2 + s)) ? moved : 0 // 1
            end
        hot, capped = column(), column(; electron_heat_flux_cap = 1 / 2)
        foreach(step!, (hot, capped))
        @test density(hot) == after(1 // 8) && density(capped) == after(1 // 16)
        s == 1 && continues(column(), column(), hot)
    end
end

@testset "Barotropic electrons push ions down the density gradient" begin
    # One resting ion of charge 4 in each lower z cell at height 11/16 leaves node
    # densities 4 + 4*(5/16) and 4 + 4*(11/16) on the two planes of unit nodes.
    kappa, B = 1 // 4, _ -> (1.0, 0.0, 0.0)
    ions, path = lattice(_ -> (0.0, 0.0, 0.0))[1:4], AdaptiveYeePathIonDensity(DENSITY)
    build(; kwargs...) = yee(B, ions, path; electron_pressure = kappa, kwargs...)
    model = build()
    step!(model)
    state = adaptive_yee_hybrid_state(model)
    pressure, gain = state.electron_pressure, kinetic(state.ions)
    @test pressure.energy_before == kappa / 2 * 4 * (Q(21 // 4)^2 + Q(27 // 4)^2)
    @test pressure.ion_work == pressure.energy_before - pressure.energy_after > 0
    # The field -kappa*dn/dz is uniform in the cell. Ion motion and the magnetic
    # force change the first kick by O(dt^2), about 2.4e-4 of its size.
    for p in state.ions
        @test isapprox(p.velocity[3], -YEE_DT * kappa * 3 / 2; rtol = 1e-3)
    end
    # The same residual bound as for the sheared ions above.
    @test abs(gain + state.receipt.magnetic_energy_change + pressure.energy_change) <= 1e-7
    @test gain > 1e-4

    # The direct step returns the model's result and the electron number flow.
    mesh = yee_mesh()
    operator, coupling = AdaptiveYeeHallInduction(mesh), AdaptiveYeeCoupling(mesh)
    solved = adaptive_yee_hybrid_step(
        operator,
        coupling,
        flux(AdaptiveYeeTopology(mesh), B),
        ions,
        path,
        YEE_DT;
        edge_atol = 1e-8,
        face_atol = 1e-8,
        position_atol = 1e-12,
        velocity_atol = 1e-12,
        max_iterations = 40,
        max_orbit_iterations = 40,
        electron_pressure = kappa,
        electron_flow = true,
    )
    @test solved.magnetic == state.magnetic && solved.electric == state.electric
    @test same(solved.ions, state.ions)
    flow = solved.electron_flow
    @test sort(flow.number_before) == [fill(Q(21 // 4), 4); fill(Q(27 // 4), 4)]
    @test sum(flow.number_after) == 48 && iszero(sum(flow.work))

    # A uniform specific tracer a follows the same law with kappa = a^2. Each field
    # is within 2e-8 of the solution, which shifts a velocity by dt*4e-8.
    tracer = flow.number_before .// 2
    uniform = yee(B, ions, path; electron_entropy = tracer)
    step!(uniform)
    for (p, q) in zip(adaptive_yee_hybrid_state(uniform).ions, state.ions)
        @test maximum(abs.(p.velocity .- q.velocity)) <= 1e-9
    end

    # A file saved after a regrid loads only into a model on the new mesh.
    refined = yee_mesh(((0, (1, 1, 1)),))
    regrid!(model, refined)
    mktempdir() do dir
        file = joinpath(dir, "raw")
        save_checkpoint(file, model)
        @test_throws "target configuration differs" load_checkpoint!(build(), file)
    end
    continues(build(; mesh = refined), build(; mesh = refined), model)
end

@testset "Ions in refined cells gyrate with half the interval" begin
    # Charges this small leave the uniform flux alone. Each interval then turns the
    # velocity by the midpoint rule with q*B/m = 4, here as a complex number.
    light(x, u) = (position = x, velocity = (u, 0.0, 0.0), charge = 2.0^-38, mass = 2.0^-40)
    # The last ion starts just outside the refined cell and soon enters it.
    ions = [
        light((1.5, 1.5, 1.5), 1 / 16),
        light((0.25, 0.25, 0.25), 1 / 16),
        light((1 + 1 / 256, 0.75, 0.75), -1 / 16),
    ]
    h, mesh = 1 / 4, yee_mesh(((0, (1, 1, 1)),))
    path = AdaptiveYeePathIonDensity(DENSITY)
    gyrating(ion_substeps) = yee(_ -> (0.0, 0.0, 1.0), ions, path; mesh, dt = h, ion_substeps)
    @test_throws "exceeds ion_substeps" gyrating(1)
    for (cap, counts) in ((nothing, [1, 1, 1]), (2, [1, 2, 2]))
        model = gyrating(cap)
        step!(model)
        state = adaptive_yee_hybrid_state(model)
        # A field error of 2e-8 shifts a velocity by at most 4*h*2e-8.
        for (p, q, n) in zip(ions, state.ions, counts)
            v = [p.velocity[1] * ((1 - 2im * h / n) / (1 + 2im * h / n))^k for k = 0:n]
            drift = h / n * (sum(v) - (first(v) + last(v)) / 2)
            @test maximum(abs, q.velocity .- (real(v[end]), imag(v[end]), 0)) <= 4e-8
            @test maximum(abs, q.position .- p.position .- (real(drift), imag(drift), 0)) <= 4e-8
        end
        cap === nothing && continue
        @test state.ion_substeps == (; counts, durations = [h; fill(h / 2, 4)])
        continues(gyrating(cap), gyrating(cap), model)
    end
end

@testset "Refinement keeps uniform flux while an ion crosses the interface" begin
    # A charged ion at rest and a neutral one along x leave no current, so the
    # uniform field and both straight paths are exact.
    B, start = (0.5, 0.25, 1.0), (1 - 1 / 256, 0.3125, 0.375)
    rest = ion((0.3125, 0.4375, 0.65625), (0.0, 0.0, 0.0))
    ions = [rest, ion(start, (1.0, 0.0, 0.0); q = 0.0)]
    model = yee(_ -> B, ions, AdaptiveYeePathIonDensity(DENSITY))
    refined = yee_mesh(((0, (1, 1, 1)),))
    topology = AdaptiveYeeTopology(refined)
    regrid!(model, refined)
    @test iszero(adaptive_yee_hybrid_state(model).mesh_work)
    step!(model)
    state = adaptive_yee_hybrid_state(model)
    @test state.magnetic == flux(topology, _ -> B) && all(iszero, state.electric)
    @test state.ions[1] == rest
    @test state.ions[2].position == (start[1] + YEE_DT, start[2], start[3])
    @test sum(state.ion_charge_density .* topology.cell_volumes) == DENSITY * 8 + 4
end

@testset "Raycon absorption reaches annulus electrons and ions in full" begin
    mesh = ToroidalAnnulusGrid((3, 3, 3); R0 = 2, r_inner = 1 / 4, r_outer = 1 / 2, T = Float64)
    prob = H.Raycon.cmod_parameters()
    units = PlasmaUnits(1e20, 1.0, prob.cnst.mp, prob.cnst.e, 4e-7 * pi, prob.cnst.c)
    # One segment at r = 0.35 in the outer midplane and one outside the annulus.
    y = [2.3 2.4 2.9; 0.0 0.0 0.0; 0.0 0.0 0.0; 0.0 0.0 0.0]
    dep = [0.0 0.1 0.15; 0.0 0.2 0.3; 0.0 0.05 0.05]
    path = (sigma = [0.0, 1.0, 2.0], y, dep, status = :end_of_span)
    trace = (rays = [(status = :end_of_span,)], amplitude = [path])
    electrons = raycon_annulus_heating(mesh, prob, trace; electron_species = 1, electron_power = 3)
    @test electrons.annulus_power == 3 * Q(0.1) / Q(0.15)
    receiver = (ion_species = 2, population = 1, ion_power = 1 / 4, deposition_scale = 1)
    heating = raycon_annulus_ion_heating(mesh, units, prob, trace; receiver...)
    power = heating.node_power
    @test heating.annulus_power == Q(0.2) / 4 == mesh.n[3] * sum(power)
    @test heating.outside_power == (Q(0.3) - Q(0.2)) / 4
    # Linear weights reproduce the segment midpoint, here to decimal rounding.
    radius = 1 / 4 + sum((i - 1) / 8 * power[i, j] for i = 1:3, j = 1:3) / sum(power)
    @test abs(radius - 0.35) <= 1e-14

    # The joint map splits one launch between two receivers and the remainder.
    receivers = ((ray_species = 2,), (ray_species = 3,))
    launch = (; receivers, launch_power = Q(1 // 4), calibration = Q(1))
    powers, shares = H._tah_joint_ion_ray_maps(mesh, prob, trace, launch)
    @test powers[1] == power && mesh.n[3] * sum(powers[2]) == Q(0.05) / 4
    @test sum(sum, shares.receivers) + shares.other + shares.unallocated == Q(1 // 4)

    # The plasma rests in equilibrium, so its kinetic energy is the ion RF work.
    h, rate = 1 / 1024, Q(1 // 1024)
    for source in ((rf_heating = electrons,), (ion_rf_heating = heating,))
        p = ParticleSet{3,Float64}(144; q = 1, m = 2)
        load_toroidal_annulus_cold!(p, mesh; number_density = 1, particles_per_cell = (2, 2, 2))
        beta0 = toroidal_annulus_vacuum_flux(mesh; strength = 1.0)
        plasma = (; beta0, pe0 = fill(1 / 8, mesh.n), pressure_reservoir = (1 / 8, 1 / 8))
        st = ToroidalAnnulusHybridPIC(mesh, [p]; plasma..., source...)
        init!(st, [p])
        step!(st, [p], h)
        d = toroidal_annulus_diagnostics(st, [p])
        if haskey(source, :rf_heating)
            @test d.rf_heating.cumulative_work == rate * electrons.annulus_power
            continue
        end
        mapped, receipt = rate * heating.annulus_power, d.ion_rf_heating
        @test iszero(receipt.total_pending) && receipt.cumulative_work.ideal == mapped
        @test receipt.cumulative_partition.mapped_absorption == mapped
        energy = sum(i -> p.weight[i] * sum(v -> v[i]^2, p.v), eachindex(p.weight))
        @test isapprox(energy, Float64(mapped); rtol = 1e-10)
        # Equilibrium velocities near 1e-14 times the mass 15 bound the momentum.
        @test all(v -> abs(sum(p.weight .* v)) <= 1e-12, p.v)
    end
end
end # module
