# Gyrocentres on an adaptive mesh with trilinear finite elements. The guide field is uniform
# along z, and each marker spreads its charge evenly over the points of its Larmor ring.
using HybridPlasmaPIC, LinearAlgebra, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const L, B0, PERMITTIVITY, DT = (4.0, 8.0, 2.0), 2.0, 0.25, 0.125

grid(cells, lengths = L) = CartesianAMRHierarchy(cells, lengths; periodic = true)
function slab(mesh, species; options...)
    settings = (; B0, permittivity = PERMITTIVITY, dt = DT, nring = 3, rtol = 1e-12)
    return AdaptiveSlabGyrokineticPIC(mesh, species; settings..., options...)
end
const report = slab_gyrokinetic_diagnostics

# One column for each marker with its position and its velocity.
each(f, species) = [f(p, i) for p in species for i in eachindex(p.mu)]
phase(species) = reduce(hcat, each((p, i) -> [getindex.(p.X, i)..., p.vpar[i]], species))

# Quadratic forms of the potential on n nodes along each axis, for its slopes across the guide
# field and along it. Hat functions of the width h have the integrals 2h/3 and h/6 of their
# products with themselves and with a neighbor, and their slopes have 2/h and -1/h.
function forms(n)
    circle(a, b) = [(i == j) * a + b * count(==(j), mod1.((i - 1, i + 1), n)) for i = 1:n, j = 1:n]
    values, slopes = circle.(2 .* L ./ 3n, L ./ 6n), circle.(2n ./ L, -n ./ L)
    form(d) = kron((k == d ? slopes[k] : values[k] for k = 3:-1:1)...)
    return form(1) + form(2), form(3)
end

# Values and slopes of all nodal functions at x.
function shape(x, n)
    (a, da), (b, db), (c, dc) = map(x, L ./ n) do position, h
        value, slope, cell = zeros(n), zeros(n), floor(Int, position / h)
        part = position / h - cell
        for (node, v, s) in ((cell + 1, 1 - part, -1 / h), (cell + 2, part, 1 / h))
            value[mod1(node, n)] += v
            slope[mod1(node, n)] += s
        end
        return value, slope
    end
    return kron(c, b, a), hcat(kron(c, b, da), kron(c, db, a), kron(dc, b, a))
end

# The three ring points of each marker.
function rings(species, y)
    radius = each((p, i) -> sqrt(2p.m * p.mu[i] / B0) / abs(p.q), species)
    turns = [(cospi(2k / 3), sinpi(2k / 3), 0) for k = 0:2]
    return [Tuple(y[1:3, i]) .+ radius[i] .* turn for turn in turns, i in axes(y, 2)]
end

# The equations on a uniform mesh of n cells along each axis.
function reference(species, n)
    charge = each((p, i) -> p.q * p.weight[i], species)
    ratio = each((p, i) -> p.q / p.m, species)
    chi = sum(each((p, i) -> p.m * p.weight[i], species)) / (prod(L) * B0^2)
    across, along = forms(n)
    matrix = (PERMITTIVITY + chi) * across + PERMITTIVITY * along
    return function (y)
        shapes = shape.(rings(species, y), n)
        mean(part) = [sum(part, ring) / 3 for ring in eachcol(shapes)]
        rho = sum(charge .* mean(first))
        # The sum of the nodal values is zero.
        phi = (matrix .+ 1) \ rho
        E = reduce(hcat, [-slopes' * phi for slopes in mean(last)])
        rates = [E[2, :]' / B0; -E[1, :]' / B0; y[4, :]'; (ratio .* E[3, :])']
        power = sum(charge .* y[4, :] .* E[3, :])
        polarization, field = chi * dot(phi, across, phi) / 2, dot(rho, phi) / 2
        return (; rho, phi, rates, power, polarization, field)
    end
end
function advance(solve, y)
    a = solve(y)
    b = solve(y + DT / 2 * a.rates)
    c = solve(y + DT / 2 * b.rates)
    d = solve(y + DT * c.rates)
    change(name) = DT / 6 * (a[name] + 2b[name] + 2c[name] + d[name])
    return y + change(:rates), change(:power)
end

@testset "One step on a uniform mesh solves the equations" begin
    ions = GyrocentreSet{Float64}(2; q = 2, m = 16)
    electrons = GyrocentreSet{Float64}(2; q = -1, m = 2)
    # One marker leaves the box through its upper end and one through the lower end. The ring of
    # the second ion crosses two sides of the box.
    foreach((a, b) -> a .= b, ions.X, ((0.6, 3.8), (1.3, 7.8), (0.3, 1.9)))
    foreach((a, b) -> a .= b, electrons.X, ((2.3, 1.2), (3.7, 7.9), (1.1, 0.2)))
    ions.vpar .= (0.5, 1.5)
    electrons.vpar .= (-1, -2.5)
    ions.mu .= (1 / 64, 1 / 32)
    electrons.mu .= (1 / 16, 0)
    ions.weight .= (1, 0.5)
    electrons.weight .= (2, 1)
    species = [ions, electrons]
    st = slab(grid((4, 4, 4)), species)
    solve, start = reference(species, 4), phase(species)
    finish, work = advance(solve, start)
    opening, closing = solve(start), solve(finish)
    @test step!(st) === st
    found, box = phase(species), [L...]
    @test maximum(abs, rem.(found[1:3, :] - finish[1:3, :], box, RoundNearest)) <= 1e-10
    @test all(0 .<= found[1:3, :] .< box)
    @test found[4, :] ≈ finish[4, :] atol = 1e-10
    # The field repeats itself outside of the box.
    x = (3.3, 5.9, 0.7)
    E = -shape(x, 4)[2]' * closing.phi
    @test collect(Float64, composite_electric_field(st, x .+ L)) ≈ E rtol = 1e-10

    d = report(st)
    @test (d.time, d.step, d.mesh_work, d.regrid_count) == (DT, 1, 0, 0)
    mass, charge = [16, 8, 4, 2], [2, 1, -2, -1]
    parallel(y) = sum(mass .* y[4, :] .^ 2) / 2
    heat = sum(each((p, i) -> p.weight[i] * p.mu[i] * B0, species))
    motion = [parallel(finish), heat, sum(mass .* finish[4, :])]
    @test collect(Float64, d.kinetic) ≈ motion rtol = 1e-10
    fields = [closing.polarization, closing.field - closing.polarization, closing.field]
    @test collect(Float64, d.field_energy) ≈ fields rtol = 1e-10
    @test d.inventory == (; charge = 0, absolute_charge = 6, mass = 30)

    w = d.last_work
    parts = [w.delta_kinetic, w.delta_field, w.stage_parallel_work, w.midpoint_source_work]
    change = closing.field - opening.field
    source = dot(opening.phi + closing.phi, closing.rho - opening.rho) / 2
    @test Float64.(parts) ≈ [parallel(finish) - parallel(start), change, work, source] atol = 1e-10
    @test w.kinetic_defect == w.delta_kinetic - w.stage_parallel_work
    @test w.trajectory_defect == w.stage_parallel_work + w.midpoint_source_work
    @test w.total_defect == w.kinetic_defect + w.trajectory_defect + w.field_residual_work
    @test w.total_defect == w.delta_kinetic + w.delta_field == d.evolution_work
    @test (w.opening_energy, w.closing_energy) == (d.initial_energy, d.energy)
    @test d.energy == d.initial_energy + d.evolution_work
    @test last(w.field_iterations) == d.solve_report.iterations > 0

    # Each leaf counts the ring points that it holds. The last marker is a single point.
    places = [floor.(Int, mod.(x, L) ./ L .* 4) .+ 1 for x in rings(species, finish)]
    held(share) = [sum((places .== Ref(cell)) * share) for (_, cell) in d.mesh.addresses]
    @test Float64.(d.leaf_charge) ≈ held(charge / 3)
    @test Float64.(d.leaf_absolute_charge) ≈ held(abs.(charge) / 3)
    @test d.leaf_ring_samples == held([1, 1, 1, 1 / 3])
    node(x) = 1 + sum(Int.(x ./ L .* 4) .* (1, 4, 16))
    @test Float64.(d.nodal_charge) ≈ closing.rho[node.(d.mesh.vertices[d.mesh.masters])]
    @test maximum(abs, d.gauss_residual) <= d.solve_report.tolerance
end

# A heavy ion that stays in its cell of the base mesh, and an electron that crosses the height
# of such a cell in two steps. Without refinement, both cells hold four times the mean density.
function pair()
    ion, electron = GyrocentreSet{Float64}(1; q = 1, m = 16), GyrocentreSet{Float64}(1; q = -1)
    foreach(fill!, ion.X, (0.6, 1.1, 0.3))
    foreach(fill!, (electron.X..., electron.vpar), (3.1, 2.3, 0.2, 4))
    ion.mu .= 1 / 256
    return [ion, electron]
end
coarse() = slab(grid((2, 2, 2)), pair())
# Two refined cells of eight need 22 leaves.
function follow!(st; options...)
    limits = (; refine_threshold = 2, coarsen_threshold = 1, max_level = 1, max_leaves = 22)
    return adapt!(st; buffer = 0, limits..., options...)
end
cells(st) = [(0, Tuple(floor.(Int, x[1:3] ./ (2, 4, 1)) .+ 1)) for x in eachcol(phase(st.owners))]

@testset "The mesh follows the markers without a change of the model" begin
    st = coarse()
    step!(st)
    before = report(st)
    follow!(st)
    d = report(st)
    (; work, selection, time, step) = d.last_regrid
    @test Set(d.mesh.refinements) == Set(cells(st))
    @test (selection.refine_tags, selection.coarsened, selection.balance_refined) == (2, 0, 0)
    @test (time, step, d.regrid_count, d.last_work) == (DT, 1, 1, nothing)
    # The old field also belongs to the finer mesh. The new one is the best of a larger set of
    # fields, so its energy is higher.
    @test work.opening_field_energy == work.interpolated_field_energy == before.field_energy.field
    @test work.closing_field_energy == d.field_energy.field > before.field_energy.field
    @test d.mesh_work == work.mesh_work == work.resolve_work == d.energy - before.energy
    @test d.kinetic == before.kinetic
    # The same mesh once more is no change.
    @test regrid!(follow!(st), d.mesh) === st
    @test report(st).regrid_count == 1

    # The next step is that of a new model on this mesh.
    fresh = slab(d.mesh, deepcopy(st.owners))
    foreach(step!, (st, fresh))
    @test phase(st.owners) == phase(fresh.owners)
    @test report(st).energy == report(fresh).energy
    # The electron has left its cell, which becomes coarse again.
    follow!(st)
    d = report(st)
    (; selection) = d.last_regrid
    @test Set(d.mesh.refinements) == Set(cells(st))
    @test (selection.refine_tags, selection.coarsened, d.regrid_count) == (1, 1, 2)

    # A coarser mesh keeps the old potential at its nodes.
    potential = zeros(length(d.mesh.masters))
    potential[d.mesh.free] .= d.phi
    nodes = Dict(zip(d.mesh.vertices[d.mesh.masters], potential))
    u = [nodes[(2x, 4y, z)] for x = 0:1, y = 0:1, z = 0:1]
    regrid!(st, grid((2, 2, 2)))
    (; work) = report(st).last_regrid
    across, along = forms(2)
    chi = 17 / (prod(L) * B0^2)
    matrix = (PERMITTIVITY + chi) * across + PERMITTIVITY * along
    @test Float64(work.interpolated_field_energy) ≈ dot(vec(u), matrix, vec(u)) / 2 rtol = 1e-12
    @test work.interpolation_work == work.interpolated_field_energy - d.field_energy.field
    fresh = report(slab(grid((2, 2, 2)), deepcopy(st.owners)))
    @test work.closing_field_energy == fresh.field_energy.field
    @test report(st).energy == d.initial_energy + d.evolution_work + d.mesh_work + work.mesh_work

    # A new start forgets the history.
    d = report(init!(st))
    @test (d.time, d.step, d.regrid_count, d.evolution_work, d.mesh_work) == (0, 0, 0, 0, 0)
    @test d.initial_energy == d.energy == fresh.energy
end

# A saved state with a changed record of its last change of the mesh.
function remeshed(s; changes...)
    old = last(s.remesh.entries)
    values = [get(changes, name, getfield(old, name)) for name in fieldnames(typeof(old))]
    s.remesh.entries[end] = typeof(old)(values...)
    return s
end
raised(record, names...) = merge(record, NamedTuple{names}(map(name -> record[name] + 1, names)))
chosen(s; changes...) =
    remeshed(s; selection = merge(last(s.remesh.entries).selection, (; changes...)))
worked(s, names...) = remeshed(s; work = raised(last(s.remesh.entries).work, names...))
unwitnessed(s) = (; s..., latest = nothing, previous = nothing)

@testset "A restart repeats the run, and a damaged checkpoint changes nothing" begin
    energies = (:opening_field_energy, :interpolated_field_energy, :closing_field_energy)
    check_restart(
        coarse,
        st -> (step!(st); follow!(st); step!(st));
        refused = [
            "record layout differs" => s -> (; s..., extra = 1),
            "fixed policy differs" => s -> (; s..., schema = 2),
            "checkpoint clock differs" => s -> (; s..., time = 2s.time),
            "field and kinetic ledger differs" => s -> raised(s, :mesh_work),
            "population layout differs" => s -> (pop!(s.species); s),
            "record layout differs" => s -> (; s..., species = fill((;), length(s.species))),
            "fixed marker data differs" => s ->
                (; s..., species = [(; p..., q = Float32(p.q)) for p in s.species]),
            "phase has invalid vectors" => s -> (s.species[1].vpar[1] = NaN; s),
            "position is outside its chart" => s -> (s.species[1].X[1][1] = L[1]; s),
            "fixed marker data differs" => s -> (s.species[1].mu[1] += 1; s),
            "unbound opening phase" => s -> (; s..., latest = nothing),
            "step witness has the wrong layout" => s -> (; s..., previous = nothing),
            "remesh history is invalid" => s -> (empty!(s.remesh.entries); s),
            "storage arrays overlap" => s -> (; s..., previous = s.remesh.opening),
            "lacks its remesh history" => s -> (; s..., remesh = nothing),
            "remesh clock is outside" => s -> remeshed(s; step = 9),
            "adjacent remesh work or clocks" =>
                s -> (append!(s.remesh.entries, s.remesh.entries); s),
            "remesh work does not close" => s -> worked(s, :mesh_work),
            "refinements are not canonical" =>
                s -> remeshed(s; refinements = reverse(s.refinements)),
            "includes an unchanged hierarchy" => s -> remeshed(s; refinements = ()),
            "violates its recorded controls" => s -> chosen(s; max_leaves = 21),
            "active mesh or cumulative work" => s -> (; s..., refinements = ()),
            "density selection did not replay" => s -> chosen(s; refine_tags = 3),
            "latest remesh did not replay" => s -> worked(s, energies...),
            "step report at a segment boundary" => s -> remeshed(s; s.step, s.time),
            "must retain marker coordinates" => s -> remeshed(unwitnessed(s); s.step, s.time),
            "lacks its latest accepted step" => unwitnessed,
            "latest RK4 trajectory or work" => s -> (s.previous[1].vpar[1] += 1; s),
            "does not start at the transferred" => s -> (s.remesh.opening[1].vpar[1] += 1; s),
            "endpoint potential, charge or energy" => s -> (s.field.phi[1] += 1; s),
        ],
    )
end

@testset "A checkpoint between two steps holds the new mesh" begin
    st, twin = coarse(), coarse()
    start = H._agk_checkpoint(st)
    boundary = H._agk_checkpoint(follow!(st))
    H._agk_restore!(twin, boundary)
    @test isempty(differences(saved_state(twin), saved_state(st)))
    foreach(step!, (st, twin))
    @test isempty(differences(saved_state(twin), saved_state(st)))
    # One unit of energy moves between two records, so that their sum is still right.
    for (message, state, from, to) in (
        ("segment opening energy differs", start, :evolution_work, :initial_energy),
        ("lacks its remesh history", start, :evolution_work, :mesh_work),
        ("cannot carry evolution work", boundary, :initial_energy, :evolution_work),
    )
        moved = merge(raised(state, to), NamedTuple{(from,)}((state[from] - 1,)))
        check_rejected(() -> H._agk_restore!(st, moved), message, st)
    end
end

@testset "Initial remeshing contributes only mesh work" begin
    st = step!(follow!(coarse()))
    saved = H._agk_checkpoint(st)
    @test saved.evolution_work == saved.latest.total_defect
    @test !iszero(saved.mesh_work)
    damaged = merge(
        saved,
        (initial_energy = saved.initial_energy + 1, evolution_work = saved.evolution_work - 1),
    )
    message = "first step differs from its evolution work"
    check_rejected(() -> H._agk_restore!(st, damaged), message, st)

    st.initial_energy += 1
    st.evolution_work -= 1
    before = contents(st)
    for call in (report, step!, follow!, H._agk_checkpoint)
        @test_throws message call(st)
        @test isempty(differences(contents(st), before))
    end
end

@testset "A stale opening cannot replace an existing checkpoint" begin
    st = step!(coarse())
    st.previous[1].vpar[1] += 1
    damaged = contents(H._agk_checkpoint(st))
    mktempdir() do dir
        path = joinpath(dir, "state")
        write(path, "keep")
        for save in (save_checkpoint, (p, s) -> archive_run(p, s; rng_seed = 1))
            @test_throws "latest RK4 trajectory or work" save(path, st)
            @test read(path, String) == "keep"
            @test isempty(differences(contents(H._agk_checkpoint(st)), damaged))
        end
    end
end

@testset "Field queries and mesh selection use only the accepted ring deposits" begin
    st = coarse()
    storage = H._agk_field_arrays(st._accepted_field)
    step!(st)
    @test all(pair -> pair[1] === pair[2], zip(storage, H._agk_field_arrays(st._accepted_field)))
    sample = (0.25, 0.5, 0.125)
    query(st) = composite_electric_field(st, sample)
    for values in H._agk_field_arrays(st.field)
        original = values[1]
        values[1] += 1
        damaged = contents(st)
        for call in (query, report, follow!, step!, H._agk_checkpoint)
            @test_throws "opening receipt does not match" call(st)
            @test isempty(differences(contents(st), damaged))
        end
        values[1] = original
    end
    # A restore may replace an edited field on a different hierarchy.
    saved = H._agk_checkpoint(st)
    expected = query(st)
    follow!(st)
    st.field.raw[1] += 1
    H._agk_restore!(st, saved)
    @test query(st) == expected
    st.field.leaf_absolute_charge[1] += 1
    @test query(init!(st)) == expected
    @test report(st).step == 0
end

@testset "The model names each unusable input and state" begin
    mesh, species = grid((2, 2, 2)), pair()
    with(; options...) = slab(mesh, species; options...)
    function weighted(weights)
        markers = pair()
        foreach((p, w) -> fill!(p.weight, w), markers, weights)
        return slab(mesh, markers)
    end
    check_inputs(
        "gyrokinetics requires nearest rounding" => () -> without_subnormals(with),
        "same fully periodic" => () -> slab(CartesianAMRHierarchy((2, 2, 2), L), species),
        "offset arrays are not supported" =>
            () -> slab(mesh, view([species; species], Base.IdentityUnitRange(2:3))),
        "ordered gyrocentre populations" => () -> slab(mesh, GyrocentreSet{Float64}[]),
        "of the mesh precision" => () -> slab(mesh, [GyrocentreSet{Float32}(1)]),
        "storage arrays overlap" => () -> slab(mesh, [species[1], species[1]]),
        "B0 must be finite and positive" => () -> with(; B0 = 0.0),
        "permittivity must be finite and positive" => () -> with(; permittivity = 0.0),
        "dt must be finite and positive" => () -> with(; dt = 0.0),
        "rtol must be finite and non-negative" => () -> with(; rtol = -1.0),
        "atol must be finite and non-negative" => () -> with(; atol = -1.0),
        "requires rtol < 1" => () -> with(; rtol = 1.0),
        "and a positive field tolerance" => () -> with(; rtol = 0.0),
        "maxiter must be a nonnegative" => () -> with(; maxiter = -1),
        "nring must be a positive integer" => () -> with(; nring = 0),
        "ring count needs at least three" => () -> with(; nring = 2),
        "exactly neutral signed populations" => () -> weighted((2, 1)),
        "of positive total mass" => () -> weighted((0, 0)),
    )
    st = with()
    for (message, operation) in (
        "gyrokinetics requires nearest rounding" => () -> without_subnormals(() -> step!(st)),
        "population order or count differs" => () -> step!(st, st.owners[1:1]),
        "population identity differs" => () -> step!(st, reverse(st.owners)),
        "dt must be finite and non-negative" => () -> step!(st, -DT),
        "must remain nonnegative and representable" => () -> step!(st, big"1e-400"),
        "requires its configured fixed interval" => () -> step!(st, DT / 2),
        "requires finite coordinates" => () -> composite_electric_field(st, (NaN, 1.0, 1.0)),
        "same fully periodic" => () -> regrid!(st, grid((4, 4, 4))),
        "same fully periodic" => () -> regrid!(st, grid((2, 2, 2), 2 .* L)),
        "selection controls must fit Int" => () -> follow!(st; max_level = -1),
        "selection controls must fit Int" => () -> follow!(st; buffer = -1),
        "selection controls must fit Int" => () -> follow!(st; max_leaves = 0),
        "refine threshold must be finite and positive" => () -> follow!(st; refine_threshold = 0),
        "coarsen threshold must be finite" => () -> follow!(st; coarsen_threshold = -1),
        "need 0 ≤ coarsen < refine" => () -> follow!(st; coarsen_threshold = 2),
        "leaf budget is below its base mesh" => () -> follow!(st; max_leaves = 7),
        "proposal exceeds its leaf budget" => () -> follow!(st; max_leaves = 21),
    )
        check_rejected(operation, message, st)
    end
    @test step!(st, 0) === st && report(st).step == 0
    follow!(st)
    message = "maximum level, buffer or leaf budget is invalid"
    check_rejected(() -> follow!(st; max_level = 0), message, st)
    # The acceleration of this electron has no finite Float64 value.
    light = GyrocentreSet{Float64}(1; q = -1024, m = 1e-307)
    foreach(fill!, (light.X..., light.weight), (3.1, 2.3, 0.2, 1 / 1024))
    st = slab(mesh, [pair()[1], light])
    check_rejected(() -> step!(st), "characteristic exceeds represented range", st)

    for (message, change) in (
        "already has an active operation" => st -> st.busy[] = true,
        "storage arrays overlap" => st -> st.candidate = st.phase,
        "storage arrays overlap" => st -> st.rates[1][1] = st.previous[1],
        "different marker layout" => st -> pop!(st.trial[1].vpar),
        "fixed marker data or array binding" => st -> st.owners[1].mu[1] += 1,
        "marker motion changed without init!" => st -> st.owners[1].vpar[1] += 1,
        "clock is outside the completed" => st -> st.time = 1,
        "energy ledger differs" => st -> st.mesh_work += 1,
        "opening receipt does not match" => st -> st.field.phi[1] += 1,
    )
        st = coarse()
        change(st)
        before = contents(st)
        @test_throws message step!(st)
        @test isempty(differences(contents(st), before))
    end
end
