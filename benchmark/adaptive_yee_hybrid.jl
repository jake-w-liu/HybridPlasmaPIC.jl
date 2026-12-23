# Time of one step and of one change of the mesh of `AdaptiveYeeHybridPIC`, for meshes with and
# without refined cells and for three models of the electron pressure.
#
#   julia --threads=1 --project=. benchmark/adaptive_yee_hybrid.jl
#
# Times are observations without a gate. `digest` depends on every bit of the final fields,
# ions and electrons, so equal digests of two revisions show equal results.
# A case whose step is refused prints the reason. Sampled profiles of the source lines follow
# the case with barotropic electrons on eight cells, one of them refined.
using HybridPlasmaPIC, Profile
using Random: Xoshiro
using SHA: sha256

const Q = Rational{BigInt}
const PER_CELL = 4
const STEPS = 2
# A profile of this many seconds shows every source line above one percent.
const PROFILE_SECONDS, PROFILE_INTERVAL = 10.0, 2e-3
const CORNER = ((0, (1, 1, 1)),)
# The tracer of the adiabatic electrons belongs to the volume of a node. Its density varies.
tracer(volumes) = [16v * (1 + Q(mod(i, 8), 64)) for (i, v) in enumerate(volumes)]
const ELECTRONS = (
    barotropic = _ -> (electron_pressure = 1 // 4,),
    adiabatic = volumes -> (electron_entropy = tracer(volumes),),
    conducting = volumes -> (
        electron_entropy = tracer(volumes),
        electron_heat_power_density = 1 // 1024,
        electron_diffusivity = 1 // 16,
    ),
)

# Cubic cells with side 1/2, four ions in each and a sheared magnetic field.
box(n, refinements) =
    CartesianAMRHierarchy((n, n, n), (n / 2, n / 2, n / 2), refinements; periodic = true)

function load(n, refinements, electrons)
    mesh = box(n, refinements)
    topology = AdaptiveYeeTopology(mesh)
    magnetic = map(topology.faces) do face
        area = prod(face.upper[d] - face.lower[d] for d = 1:3 if d != face.axis)
        Q((1.0, face.lower[1] < n / 4 ? 0.25 : -0.25, 0.0)[face.axis]) * area
    end
    volumes = zeros(Q, length(topology.vertices))
    HybridPlasmaPIC._ayhy_each_nodal_volume(AdaptiveYeeCoupling(mesh)) do _, node, volume
        volumes[node] += volume
    end
    rng = Xoshiro(1)
    ions = map(Iterators.product(1:PER_CELL, CartesianIndices((n, n, n)))) do (_, cell)
        position = ntuple(d -> (cell[d] - 1 + rand(rng)) / 2, 3)
        velocity = ntuple(_ -> 0.25 * randn(rng), 3)
        # Four charges of 1/8 in a cell of volume 1/8 give the electron density 4.
        (; position, velocity, charge = 0.125, mass = 0.125)
    end
    return AdaptiveYeeHybridPIC(
        mesh,
        magnetic,
        vec(ions),
        AdaptiveYeePathIonDensity(4);
        # The pressure of the electrons limits the step on small cells.
        dt = isempty(refinements) ? 1 / 64 : 1 / 256,
        edge_atol = 1e-8,
        face_atol = 1e-8,
        position_atol = 1e-12,
        velocity_atol = 1e-12,
        max_iterations = 60,
        max_orbit_iterations = 60,
        electrons(volumes)...,
    )
end

function digest(model)
    state = adaptive_yee_hybrid_state(model)
    parts = Any[state.magnetic, state.electric, state.ions]
    for name in (:electron_adiabatic, :electron_adiabatic_conduction)
        haskey(state, name) && push!(parts, getproperty(state, name).entropy_after)
    end
    return bytes2hex(sha256(repr(parts)))[1:16]
end

function show_profile(name, operation)
    Profile.init(; n = 10^7, delay = PROFILE_INTERVAL)
    Profile.clear()
    start = time()
    Profile.@profile while time() - start < PROFILE_SECONDS
        operation()
    end
    println("profile of ", name)
    Profile.print(
        IOContext(stdout, :displaysize => (1000, 200));
        C = true,
        format = :flat,
        sortedby = :count,
        mincount = round(Int, PROFILE_SECONDS / PROFILE_INTERVAL / 100),
    )
    return nothing
end

function measure(n, refinements, name, electrons; profiled = false)
    model = load(n, refinements, electrons)
    # The other mesh gains or loses the refined corner.
    meshes = (box(n, isempty(refinements) ? CORNER : ()), box(n, refinements))
    try
        step!(model)
    catch err
        println((; cells = n^3, refined = !isempty(refinements), electrons = name))
        println("    refused: ", sprint(showerror, err))
        return nothing
    end
    steps = [@timed(step!(model)) for _ = 1:STEPS]
    stepped = digest(model)
    foreach(mesh -> regrid!(model, mesh), meshes)
    changes = [@timed(regrid!(model, mesh)) for mesh in meshes]
    println((;
        cells = n^3,
        refined = !isempty(refinements),
        electrons = name,
        step_s = minimum(sample -> sample.time, steps),
        step_mb = minimum(sample -> sample.bytes, steps) / 1e6,
        regrid_s = map(sample -> sample.time, Tuple(changes)),
        regrid_mb = map(sample -> sample.bytes / 1e6, Tuple(changes)),
        digest = stepped,
        regrid_digest = digest(model),
    ))
    flush(stdout)
    if profiled
        show_profile("step", () -> step!(model))
        show_profile("regrid", () -> foreach(mesh -> regrid!(model, mesh), meshes))
    end
    return nothing
end

for refinements in ((), CORNER), (name, electrons) in pairs(ELECTRONS)
    profiled = !isempty(refinements) && name === :barotropic
    measure(2, refinements, name, electrons; profiled)
end
measure(4, (), :barotropic, ELECTRONS.barotropic)
