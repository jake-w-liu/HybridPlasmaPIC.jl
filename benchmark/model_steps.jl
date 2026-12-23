# Time and allocation of one complete step of the serial models that have no benchmark of their
# own, with sampled profiles of their source lines.
#
#   julia --threads=1 --project=. benchmark/model_steps.jl [NAME...]
#
# Without names every case runs. Times are observations without a gate, and a case that refuses
# its step prints the reason. `us` is the time per particle or, without particles, per cell.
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
flux(mesh) =
    [(1 - x^2 - z^2)^2 / 8 * (hypot(x, z) < 0.99) for (x, z) in toroidal_solid_topology(mesh).meridian]

function solid_hall()
    mesh = torus()
    st = ToroidalSolidHall(mesh; poloidal_flux = flux(mesh), resistivity = 1 / 64)
    return () -> step!(st, 1e-4), length(toroidal_solid_topology(mesh).triangles)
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
    return () -> step!(st, 1e-4), count
end

function solid_electrostatic()
    count = 2000
    ions = [torus_plasma(count; speed = 0.05)]
    st = init!(ToroidalSolidElectrostaticPIC(torus(), ions), ions)
    return () -> step!(st, ions, 1e-3), count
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
    return () -> step!(st, 1e-3), count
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
    return () -> step!(st, ions, 1 / 64), count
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
    return () -> step!(st, 1 / 64), count
end

function slab_gyrokinetic()
    rng, count, lengths = Xoshiro(1), 2048, (8.0, 8.0, 8.0)
    ions = GyrocentreSet{Float64}(count; q = 1.0, m = 1.0)
    for i = 1:count
        foreach(d -> ions.X[d][i] = lengths[d] * rand(rng), 1:3)
        ions.vpar[i], ions.mu[i] = randn(rng), randn(rng)^2 / 2
    end
    ions.weight .= prod(lengths) / count
    st = SlabGyrokineticPIC(FourierGrid((8, 8, 8), lengths), [ions]; B0 = 1.0, Te = 1.0)
    init!(st, [ions])
    return () -> step!(st, [ions], 1 / 64), count
end

function static_composite()
    mesh, count = StaticAMRHierarchy1D(64, 64.0, ((1, 17, 48),)), 2000
    ions = [plasma(Val(1), count, (64.0,))]
    fill!.(only(ions).v[2:3], 0.0) # The model moves particles along its line only.
    st = StaticCompositeElectrostaticPIC(
        mesh,
        ions;
        shape = YeeTriangularCloud(1 / 4),
        background_charge = -1.0,
    )
    init!(st, ions)
    return () -> step!(st, ions, 1 / 64), count
end

function implicit_yee()
    cells, lengths, count = (16, 16), (4.0, 4.0), 1024
    electrons = plasma(Val(2), count, lengths; q = -1.0)
    ions = plasma(Val(2), count, lengths; m = 25.0, speed = 0.02, seed = 2)
    grid = YeeGrid(cells, lengths; boundaries = (:periodic, :periodic))
    st = ImplicitYeeEMPICStepper(
        grid,
        [electrons, ions];
        c = 4.0,
        shape = YeeTriangularCloud(0.25),
    )
    init!(st, [electrons, ions])
    return () -> step!(st, [electrons, ions], 1 / 32), 2count
end

function adaptive_yee_empic()
    lengths, count = (3.0, 1.5, 2.25), 100
    mesh = CartesianAMRHierarchy((3, 3, 3), lengths, ((0, (2, 2, 2)),); periodic = true)
    ions = plasma(Val(3), count, lengths; speed = 1.0)
    electrons = plasma(Val(3), count, lengths; q = -1.0, speed = 1.0, seed = 2)
    st = AdaptiveYeeEMPIC(AdaptiveYeeCoupling(mesh), [ions, electrons])
    return () -> step!(st, 1 / 64), 2count
end

const CASES = (;
    solid_hall,
    solid_hybrid,
    solid_electrostatic,
    guiding_centre,
    implicit_hybrid,
    quasineutral_inertial,
    slab_gyrokinetic,
    static_composite,
    implicit_yee,
    adaptive_yee_empic,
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

function measure(name, build)
    try
        operation, count = build()
        operation()
        samples = [@timed(operation()) for _ = 1:SAMPLES]
        seconds = sort!(map(sample -> sample.time, samples))[(end+1)÷2]
        megabytes = minimum(sample -> sample.bytes, samples) / 1e6
        println((; name, count, ms = 1e3 * seconds, us = 1e6 * seconds / count, megabytes))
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
