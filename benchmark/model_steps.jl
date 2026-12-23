# Time and allocation of one complete step of the serial models that have no benchmark of their
# own, with sampled profiles of their source lines. A second line for each case has the time to
# start the model and to save and load it, the size of its file and the largest memory of the
# process so far.
#
#   julia --threads=1 --project=. benchmark/model_steps.jl [NAME...]
#
# Without names every case runs. Times are observations without a gate, and a case that refuses
# its step prints the reason. `us` is the time per particle or, without particles, per cell. The
# digest of the state after the timed steps shows whether two revisions agree in every bit.
# Compare times and digests of one machine only. The script therefore also measures the older
# checkouts `baseline`, `baseline2` and so on in the root of the package, if there are any.
# shared_environment.jl prepares them.
using HybridPlasmaPIC, Profile
using Random: Xoshiro

const SAMPLES = 3
# A profile of this many seconds shows every source line above two percent.
const PROFILE_SECONDS, PROFILE_INTERVAL = 4.0, 2e-3

# Uniform thermal particles in a periodic or bounded box.
function plasma(::Val{D}, count, lengths; q = 1.0, m = 1.0, speed = 0.1, seed = 1) where {D}
    rng, ps = Xoshiro(seed), ParticleSet{D,Float64}(count; q, m)
    for p = 1:count
        foreach(d -> ps.x[d][p] = lengths[d] * rand(rng), 1:D)
        foreach(c -> ps.v[c][p] = speed * randn(rng), 1:3)
    end
    ps.weight .= prod(lengths) / count
    ps.id .= (1:count) .+ (seed - 1) * count
    return ps
end

# Markers in the meridian of a solid torus, away from its wall.
function torus_plasma(count; speed)
    rng, ps = Xoshiro(1), ParticleSet{3,Float64}(count; q = 1.0, m = 1.0)
    for p = 1:count
        radius, angle = 0.7 * sqrt(rand(rng)), 2pi * rand(rng)
        ps.x[1][p], ps.x[2][p] = radius .* (cos(angle), sin(angle))
        ps.x[3][p] = rand(rng)
        foreach(c -> ps.v[c][p] = speed * randn(rng), 1:3)
    end
    ps.weight .= 1 / count
    return ps
end

torus() = ToroidalSolidGrid((6, 24); R0 = 3, a = 1, T = Float64)
function flux(mesh)
    height(x, z) = hypot(x, z) < 0.99 ? (1 - x^2 - z^2)^2 / 8 : 0.0
    return [height(x, z) for (x, z) in toroidal_solid_topology(mesh).meridian]
end

function solid_hall()
    mesh = torus()
    st = ToroidalSolidHall(mesh; poloidal_flux = flux(mesh), resistivity = 1 / 64)
    return () -> step!(st, 1e-4), length(toroidal_solid_topology(mesh).triangles), st, (st,)
end

function solid_hybrid()
    mesh, count = torus(), 1000
    ions = torus_plasma(count; speed = 0.02)
    st = ToroidalSolidHybridPIC(
        mesh,
        [ions];
        poloidal_flux = flux(mesh),
        background_charge_density = 1.0,
    )
    return () -> step!(st, 1e-4), count, st, (st,)
end

function solid_electrostatic()
    count = 2000
    ions = [torus_plasma(count; speed = 0.05)]
    st = init!(ToroidalSolidElectrostaticPIC(torus(), ions), ions)
    return () -> step!(st, ions, 1e-3), count, ions, (st, ions)
end

function guiding_centre()
    rng, count = Xoshiro(1), 1000
    p = GyrocentreSet{Float64}(count; q = 8.0)
    for i = 1:count
        radius, angle = 0.7 * sqrt(rand(rng)), 2pi * rand(rng)
        p.X[1][i], p.X[2][i] = radius .* (cos(angle), sin(angle))
        p.X[3][i], p.vpar[i], p.mu[i] = rand(rng), randn(rng) / 4, 1 / 64
    end
    st = ToroidalGuidingCentre(p; R0 = 3.0, a = 1, toroidal_field = 3.0, poloidal_strength = 3.0)
    return () -> step!(st, 1e-3), count, st, (st,)
end

function implicit_hybrid()
    cells, count = (16, 16), 2048
    ions = [plasma(Val(2), count, (4.0, 4.0))]
    model = HybridModel(EvolvingElectrons(5 / 3))
    st = ImplicitHybridStepper(FourierGrid(cells, (4.0, 4.0)), model, CIC(), ions)
    fill!(st.fields.B[3], 1.0)
    st.fields.B[1] .= [sinpi(2j / 16) / 8 for _ = 1:16, j = 1:16]
    fill!(st.fields.pe, 0.5)
    init!(st, ions)
    return () -> step!(st, ions, 1 / 64), count, ions, (st, ions)
end

function quasineutral_inertial()
    cells, count = 32, 1024
    ions = plasma(Val(1), count, (8.0,))
    wave = [sinpi(2i / cells) / 8 for i = 1:cells]
    st = QuasineutralInertialHybrid(
        YeeGrid((cells,), (8.0,); boundaries = (:periodic,)),
        [ions];
        electron_mass = 0.25,
        guide_field = 1.0,
        adiabatic_index = 5 / 3,
        magnetic = (wave, zero(wave)),
        internal_energy = fill(0.75, cells),
    )
    return () -> step!(st, 1 / 64), count, st, (st,)
end

function slab_gyrokinetic()
    rng, count, lengths = Xoshiro(1), 2048, (8.0, 8.0, 8.0)
    ions = GyrocentreSet{Float64}(count; q = 1.0, m = 1.0)
    for i = 1:count
        foreach(d -> ions.X[d][i] = lengths[d] * rand(rng), 1:3)
        ions.vpar[i], ions.mu[i] = randn(rng), randn(rng)^2 / 2
    end
    ions.weight .= prod(lengths) / count
    species = [ions]
    st = SlabGyrokineticPIC(FourierGrid((8, 8, 8), lengths), species; B0 = 1.0, Te = 1.0)
    init!(st, species)
    return () -> step!(st, species, 1 / 64), count, ions, (st, species)
end

# Warm ions with isothermal electrons on a sheared mesh.
function sheared_hybrid()
    cells, count = 15, 8 * 15^3
    lengths = ntuple(_ -> float(cells), 3)
    mesh = PeriodicShearGrid(FourierGrid((cells, cells, cells), lengths); amplitude = 0.5)
    ions = [plasma(Val(3), count, lengths)]
    st = ShearedPeriodicHybridPIC(mesh, ions; Te = 0.5)
    init!(st, ions)
    return () -> step!(st, ions, 1 / 64), count, ions, (st, ions)
end

function static_composite()
    mesh, count = StaticAMRHierarchy1D(64, 64.0, ((1, 17, 48),)), 2000
    ions = [plasma(Val(1), count, (64.0,))]
    ps = only(ions)
    fill!.(ps.v[2:3], 0.0) # The model moves particles along its line only.
    ps.x[1] .= 2 .+ ps.x[1] .* (60 / 64) # No particle starts next to a wall.
    st = StaticCompositeElectrostaticPIC(
        mesh,
        ions;
        shape = YeeTriangularCloud(1 / 4),
        background_charge = -1.0,
    )
    init!(st, ions)
    return () -> step!(st, ions, 1 / 64), count, ions, (st, ions)
end

# Electrons in a uniform background on a periodic plane. The middle has half the cell size.
function adaptive_composite_state()
    cells, lengths, count = (16, 16), (8.0, 8.0), 2048
    splits = Tuple((0, (i, j)) for i = 5:12 for j = 5:12)
    fine = CartesianAMRHierarchy(cells, lengths, splits; periodic = true)
    electrons = [plasma(Val(2), count, lengths; q = -1.0, speed = 0.3)]
    st = AdaptiveCompositeElectrostaticPIC(
        fine,
        electrons;
        clouds = (YeeTriangularCloud(0.25), YeeTriangularCloud(0.25)),
        periodic_neutrality = :neutralize,
    )
    coarse = CartesianAMRHierarchy(cells, lengths; periodic = true)
    return init!(st, electrons), electrons, (fine, coarse)
end
function adaptive_composite()
    st, electrons = adaptive_composite_state()
    count = length(only(electrons).weight)
    return () -> step!(st, electrons, 1 / 32), count, electrons, (st, electrons)
end
# Join the cells of the middle and split them again.
function adaptive_composite_regrid()
    st, electrons, (fine, coarse) = adaptive_composite_state()
    operation() = foreach(mesh -> regrid!(st, electrons, mesh), (coarse, fine))
    return operation, length(only(electrons).weight), st, (st, electrons)
end

function implicit_yee()
    cells, lengths, count = (16, 16), (4.0, 4.0), 1024
    electrons = plasma(Val(2), count, lengths; q = -1.0)
    ions = plasma(Val(2), count, lengths; m = 25.0, speed = 0.02, seed = 2)
    grid = YeeGrid(cells, lengths; boundaries = (:periodic, :periodic))
    species = [electrons, ions]
    st = ImplicitYeeEMPICStepper(grid, species; c = 4.0, shape = YeeTriangularCloud(0.25))
    init!(st, species)
    return () -> step!(st, species, 1 / 32), 2count, species, (st, species)
end

# Between two conducting plates that reflect both populations. The electrons cross about a quarter
# of a cell in a step.
function implicit_yee_plates()
    cells, L, count = 32, 8.0, 1024
    electrons = plasma(Val(1), count, (L,); q = -1.0, speed = 1.0)
    ions = plasma(Val(1), count, (L,); m = 25.0, speed = 0.02, seed = 2)
    species = [electrons, ions]
    st = ImplicitYeeEMPICStepper(
        YeeGrid((cells,), (L,); boundaries = (:pec,)),
        species;
        c = 4.0,
        shape = YeeTriangularCloud(0.25),
        particle_boundary = :specular,
    )
    init!(st, species)
    return () -> step!(st, species, 1 / 16), 2count, species, (st, species)
end

# Electrons and ions with one spectral Maxwell field, on each of the three kick schedules. Half of
# a step resolves the light waves.
function empic(; options...)
    g, count = FourierGrid((32, 32), (8.0, 8.0)), 16384
    electrons = plasma(Val(2), count, g.L; q = -1.0, speed = 0.3)
    ions = plasma(Val(2), count, g.L; m = 25.0, speed = 0.02, seed = 2)
    species = [electrons, ions]
    st = EMPIC(g, species; c = 4.0, n_sub = 2, options...)
    init_empic!(st, species)
    return () -> step_empic!(st, species, 1 / 32), 2count, species, (st, species)
end
empic_common() = empic()
empic_strides() = empic(; species_stride = [1, 2])
empic_calendar() = empic(; species_dt = [1 / 64, 1 / 32], event_budget = 16)

# The same populations with the periodic Poisson field alone.
function electrostatic_species()
    g, count = FourierGrid((32, 32), (8.0, 8.0)), 16384
    electrons = plasma(Val(2), count, g.L; q = -1.0, speed = 0.3)
    ions = plasma(Val(2), count, g.L; m = 25.0, speed = 0.02, seed = 2)
    species = [electrons, ions]
    st = ElectrostaticPIC(g, species)
    init_espic!(st, species)
    return () -> step_espic!(st, species, 1 / 32), 2count, species, (st, species)
end

function adaptive_yee_empic()
    lengths, count = (3.0, 1.5, 2.25), 100
    mesh = CartesianAMRHierarchy((3, 3, 3), lengths, ((0, (2, 2, 2)),); periodic = true)
    ions = plasma(Val(3), count, lengths; speed = 1.0)
    electrons = plasma(Val(3), count, lengths; q = -1.0, speed = 1.0, seed = 2)
    st = AdaptiveYeeEMPIC(AdaptiveYeeCoupling(mesh), [ions, electrons])
    return () -> step!(st, 1 / 64), 2count, st, (st,)
end

# Electron heat through the faces of a periodic plane with a hot stripe.
function face_heat(closure)
    n, lengths = 16, (4.0, 4.0)
    g, count = FourierGrid((n, n), lengths), 16n^2
    ions = plasma(Val(2), count, lengths)
    st = HybridStepper(g, HybridModel(closure; nfloor = 0.1), TSC(), count)
    st.fields.B[1] .= 1
    st.fields.B[3] .= 1 / 2
    st.fields.pe .= [1 + sinpi(2(i - 1) / n) / 2 for i = 1:n, j = 1:n]
    init!(st, ions)
    return () -> step!(st, ions, 1 / 256; NB = 2), n^2, st, (st, ions)
end
const HEAT = (; electron_mass = 1 / 100, alpha = 0.4)
face_conduction() = face_heat(FaceFluxLimitedConductingElectrons(5 / 3; kappa = 0.1, HEAT...))
joint_conduction() = face_heat(
    JointFaceFluxLimitedConductingElectrons(
        5 / 3;
        kappa_parallel = 0.1,
        kappa_perpendicular = 0.01,
        HEAT...,
    ),
)

# Warm electrons and ions between two plates with transverse fields. The cost per particle should
# not depend on their number.
function bounded_yee(count; options...)
    cells, L = 16, 8.0
    electrons, ions = map(((-1.0, 1.0, 1.0, 1), (1.0, 25.0, 0.2, 2))) do (q, m, speed, seed)
        plasma(Val(1), count, (L,); q, m, speed, seed)
    end
    shape = YeeTriangularCloud(L / cells)
    st = YeeElectromagneticPIC(YeeGrid((cells,), (L,)); shape, c = 4, options...)
    st.fields.B[2] .= 1 / 8
    species = [electrons, ions]
    init!(st, species)
    fields = (st.fields.E, st.fields.B, species)
    return () -> step!(st, species, 1 / 64), 2count, fields, (st, species)
end
specular_yee() = bounded_yee(256; particle_boundary = :specular, max_wall_contacts = 4)
specular_yee_many() = bounded_yee(2048; particle_boundary = :specular, max_wall_contacts = 4)
function open_yee(count = 256)
    source(population, side, m) = (;
        population,
        side,
        flux = sqrt(1 / (2pi * m)),
        weight = 8 / count,
        temperature = (1.0, 1.0, 1.0),
    )
    masses = (1.0, 25.0)
    sources = Tuple(source(s, side, masses[s]) for s = 1:2 for side in (:left, :right))
    thermal_inflow = (; seed = 1, max_births = 64, sources)
    particle_boundary, capture_newborns, max_drift_captures = :open, true, 64
    options = (; particle_boundary, capture_newborns, max_drift_captures, thermal_inflow)
    return bounded_yee(count; options...)
end
# Several markers reach a plate in each step.
open_yee_many() = open_yee(2048)
# A cool plasma in the middle of the box, which moves along it only.
function longitudinal_yee(model)
    cells, L = 16, 8.0
    species = map([(-1.0, 1.0, 1), (1.0, 25.0, 2)]) do (q, m, seed)
        ps = plasma(Val(1), 512, (L / 2,); q, m, speed = 0.01, seed)
        ps.x[1] .+= L / 4
        foreach(c -> fill!(ps.v[c], 0.0), 2:3)
        return ps
    end
    st = model(YeeGrid((cells,), (L,)); shape = YeeTriangularCloud(L / cells))
    init!(st, species)
    return () -> step!(st, species, 1 / 64), 1024, (st.fields.E[1], species), (st, species)
end
longitudinal_yee() = longitudinal_yee(YeeLongitudinalPIC)
absorbing_yee() = longitudinal_yee(YeeAbsorbingLongitudinalPIC)
impact_yee() = longitudinal_yee(YeeImpactLongitudinalPIC)
# The first marker starts each step beside a plate and reaches it.
function with_arrival(build)
    advance, count, fields, run = build()
    ps = first(last(run))
    function arrive()
        ps.x[1][1], ps.v[1][1] = 1 / 128, -1.0
        return advance()
    end
    return arrive, count, fields, run
end
impact_yee_contact() = with_arrival(impact_yee)

# Warm electrons and ions in a box whose walls reflect or collect them. The cost per particle
# should not depend on their number, and the record of the walls not on the number of arrivals.
function material_yee(count, cells::NTuple{D,Int}; options...) where {D}
    lengths = cells ./ 2
    electrons = plasma(Val(D), count, lengths; q = -1.0, speed = 1.0)
    ions = plasma(Val(D), count, lengths; m = 25.0, speed = 0.2, seed = 2)
    st = MaterialYeePIC(YeeGrid(cells, lengths), [electrons, ions]; dt = 1 / 32, c = 4, options...)
    return () -> step!(st), 2count, st, (st,)
end
material_yee() = material_yee(256, (8, 8))
material_yee_many() = material_yee(1024, (8, 8))
material_yee_box() = material_yee(256, (8, 8, 8))
material_yee_relativistic() = material_yee(256, (8, 8); relativistic = true, c = 8, dt = 1 / 64)
material_yee_collecting() =
    material_yee(256, (8, 8); wall_laws = ((:capture, :capture), (:capture, :capture)))

# A wave in a strip whose faint front runs through the smallest numbers into a layer.
function layer_yee()
    n, L = (512, 32), (32.0, 2.0)
    vacuum = MaxwellVacuum(YeeGrid(n, L; boundaries = (:pec, :periodic)); c = 1.0)
    (; E, B) = vacuum.fields
    for (family, field, sign) in ((:electric, E[3], 1), (:magnetic, B[2], -1))
        x, y = yee_coordinates(vacuum.g, family, family === :electric ? 3 : 2)
        field .= [sign * exp(-4 * (a - 16)^2) * (2 + sinpi(b)) for a in x, b in y]
    end
    apply_yee_pec!(vacuum.fields, vacuum.g)
    options = (; peak_rate = ((0, 4), (0, 0)), kappa_peak = ((1, 2), (1, 1)))
    dt, cells, alpha_peak = 1 / 32, ((0, 256), (0, 0)), ((0, 0.4), (0, 0))
    pml = init!(YeePML(vacuum; dt, cells, alpha_peak, options...))
    return () -> step_maxwell!(pml, dt), prod(n), (E, B), (pml,)
end

# A wave between conducting layers, which overlap in a corner.
function conductive_yee()
    n, L = (128, 64), (8.0, 4.0)
    vacuum = MaxwellVacuum(YeeGrid(n, L; boundaries = (:pec, :pec)); c = 1.0)
    (; E, B) = vacuum.fields
    x, y = yee_coordinates(vacuum.g, :electric, 3)
    E[3] .= [exp(-(a - 4)^2 - (b - 2)^2) for a in x, b in y]
    apply_yee_pec!(vacuum.fields, vacuum.g)
    options = (; cells = ((0, 32), (0, 16)), peak_rate = ((0, 4), (0, 4)), face_accounting = true)
    layer = init!(YeeConductiveLayer(vacuum; dt = 1 / 32, options...))
    return () -> step_maxwell!(layer, 1 / 32), prod(n), (E, B), (layer,)
end

const CASES = (;
    layer_yee,
    conductive_yee,
    specular_yee,
    specular_yee_many,
    open_yee,
    open_yee_many,
    longitudinal_yee,
    absorbing_yee,
    impact_yee,
    impact_yee_contact,
    material_yee,
    material_yee_many,
    material_yee_box,
    material_yee_relativistic,
    material_yee_collecting,
    solid_hall,
    solid_hybrid,
    solid_electrostatic,
    guiding_centre,
    implicit_hybrid,
    quasineutral_inertial,
    slab_gyrokinetic,
    sheared_hybrid,
    static_composite,
    adaptive_composite,
    adaptive_composite_regrid,
    implicit_yee,
    implicit_yee_plates,
    empic_common,
    empic_strides,
    empic_calendar,
    electrostatic_species,
    adaptive_yee_empic,
    face_conduction,
    joint_conduction,
)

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
        mincount = round(Int, PROFILE_SECONDS / PROFILE_INTERVAL / 50),
    )
    return nothing
end

# The state as this version of the package can report it, without its scratch arrays.
state(ps::Union{ParticleSet,GyrocentreSet}) = [getfield(ps, i) for i = 1:nfields(ps)]
state(species::AbstractVector) = map(state, species)
state(parts::Tuple) = parts
state(st::ToroidalSolidHall) = toroidal_solid_hall_fields(st)[(:poloidal_flux, :toroidal_flux)]
state(st::ToroidalSolidHybridPIC) =
    toroidal_solid_hybrid_snapshot(st)[(:poloidal_flux, :toroidal_flux, :ions)]
state(st::ToroidalGuidingCentre) = state(toroidal_guiding_centre_snapshot(st).populations)
state(st::QuasineutralInertialHybrid) =
    quasineutral_inertial_state(st)[(:particles, :electric, :magnetic, :internal_energy)]
state(st::HybridStepper) = (st.fields.pe, st.fields.B, st.fields.E)
state(st::AdaptiveCompositeElectrostaticPIC) = (st.phi,)
state(st::AdaptiveYeeEMPIC) = state(adaptive_yee_particles(st))
function state(st::MaterialYeePIC)
    (; fields, species) = material_yee_snapshot(st)
    return fields.E, fields.B, state(species)
end
# Particle sets inside of a snapshot.
fingerprint(x::Union{ParticleSet,GyrocentreSet}, seed) = fingerprint(state(x), seed)
fingerprint(x::Union{Tuple,NamedTuple}, seed) = foldl((h, y) -> fingerprint(y, h), x; init = seed)
fingerprint(x::AbstractArray, seed) = foldl((h, y) -> fingerprint(y, h), x; init = seed)
fingerprint(x, seed) = hash(x, seed)

digest(model) = string(fingerprint(state(model), UInt(0)); base = 16)

# Start, save and load a model that `build` has made before. The first save and load compile.
function show_life(name, build)
    start = @timed build()
    operation, _, model, run = start.value
    saved, loaded, size = mktempdir() do directory
        path = joinpath(directory, "run")
        save_checkpoint(path, run...)
        saved = @timed save_checkpoint(path, run...)
        opening = digest(model)
        operation()
        load_checkpoint!(run..., path)
        loaded = @timed load_checkpoint!(run..., path)
        digest(model) == opening || error("a loaded run differs from the saved one")
        return saved, loaded, filesize(path)
    end
    start_ms, save_ms, load_ms = 1e3 .* (start.time, saved.time, loaded.time)
    start_mb, save_mb, load_mb = (start.bytes, saved.bytes, loaded.bytes) ./ 1e6
    file_mb, peak_mb = size / 1e6, Sys.maxrss() / 1e6
    println((; name, start_ms, start_mb, save_ms, save_mb, load_ms, load_mb, file_mb, peak_mb))
    return nothing
end

function measure(name, build)
    try
        operation, count, model = build()
        operation()
        samples = [@timed(operation()) for _ = 1:SAMPLES]
        seconds = sort!(map(sample -> sample.time, samples))[(end+1)÷2]
        megabytes = minimum(sample -> sample.bytes, samples) / 1e6
        ms, us, bits = 1e3 * seconds, 1e6 * seconds / count, digest(model)
        println((; name, count, ms, us, megabytes, digest = bits))
        show_life(name, build)
        show_profile(name, operation)
    catch err
        println((; name), " refused: ", first(split(sprint(showerror, err), '\n')))
        isempty(ARGS) || rethrow()
    end
    flush(stdout)
    return nothing
end

for name in (isempty(ARGS) ? keys(CASES) : Symbol.(ARGS))
    measure(name, CASES[name])
end

# A checkout runs this script with its own source, and then has no baselines of its own.
const ROOT = realpath(joinpath(@__DIR__, ".."))
if realpath(dirname(Base.active_project())) == ROOT
    for directory in filter(startswith("baseline"), readdir(ROOT))
        println("revision in ", directory)
        flush(stdout)
        project = joinpath(ROOT, directory)
        run(`$(Base.julia_cmd()) --startup-file=no --project=$project $(@__FILE__) $ARGS`)
    end
end
