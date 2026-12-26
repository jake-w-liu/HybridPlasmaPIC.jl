# julia --startup-file=no --threads=1 --project=. benchmark/electron_transport_steps.jl [NAME...]
#
# Run each revision in a separate process with the same packages (shared_environment.jl).
# Compare every saved value and diagnostic, then the full next step from both file formats
# in a fresh process. Use revisions with the same physics and checkpoint policies. Report
# raw elapsed times and bytes after warmup. Peak memory includes compilation and preceding
# cases in the same process. These are observations, with no predeclared speed target.
using HybridPlasmaPIC, FFTW, Random, Serialization
Threads.nthreads() == 1 || error("Use one Julia thread")
FFTW.set_num_threads(1)
include("source_restart.jl")

# Use the field-aligned spectral reference problem of pencil_hybrid_step.jl,
# with two magnetic subcycles. The smaller 3D face grids keep the cost of
# exact paired transfers separate from the cost of an FFT.
const STEP = 1 / 128
const ALONG = (κ_parallel = 0.05, κ_perpendicular = 0.01)
const LIMIT = (electron_mass = 0.1,)
const CLOSURES = (
    isotropic = ConductingElectrons(5 / 3; κ = 0.05),
    aligned = FieldAlignedConductingElectrons(5 / 3; ALONG...),
    limited = FieldAlignedFluxLimitedConductingElectrons(5 / 3; ALONG..., LIMIT...),
    spitzer = FieldAlignedSpitzerConductingElectrons(
        5 / 3;
        ALONG...,
        LIMIT...,
        reference_temperature = 0.3,
    ),
    face = FaceFluxLimitedConductingElectrons(5 / 3; kappa = 0.05, LIMIT...),
    joint = JointFaceFluxLimitedConductingElectrons(
        5 / 3;
        kappa_parallel = ALONG.κ_parallel,
        kappa_perpendicular = ALONG.κ_perpendicular,
        reference_temperature = 0.3,
        LIMIT...,
    ),
    gyrotropic = EvolvingCGLElectrons(0.1),
)
const CASES = (keys(CLOSURES)..., :drag, :drag32, :fluid, :tensor, :inertia)

function periodic(name)
    side = name in (:face, :joint) ? 8 : 16
    n, lengths = (side, side, side), (8.0, 8.0, 8.0)
    rng, count = Xoshiro(1), 4prod(n)
    ps = ParticleSet{3,Float64}(count)
    load_lattice!(ps, (0.0, 0.0, 0.0), lengths, (4side, side, side))
    foreach(v -> v .= randn(rng, count) ./ 4, ps.v)
    fill!(ps.weight, prod(lengths) / count)
    options = name in (:limited, :spitzer) ? (; η = 0.01) : (;)
    model = HybridModel(CLOSURES[name]; nfloor = 0.05, options...)
    st = HybridStepper(FourierGrid(n, lengths), model, CIC(), count)
    for I in CartesianIndices(n)
        x, y, z = map(i -> 2 * (i - 1) / side, Tuple(I))
        st.fields.B[1][I] = 0.5 + sinpi(y) / 8
        st.fields.B[2][I] = cospi(z) / 8
        st.fields.B[3][I] = 0.5 + sinpi(x) / 8
        st.fields.pe[I] = 0.3 + sinpi(x) / 16 + cospi(y) / 16
    end
    if name === :gyrotropic
        gyrotropic_electron_pressures(st).parallel .= st.fields.pe
    end
    species = [ps]
    return init!(st, species), species
end

# Light and heavy ions contribute equal charge. All cell groups start warm
# except the second species in the drag plane, which starts as a cold beam.
function populations(n::NTuple{D,Int}, lengths::NTuple{D,T}; cold = false) where {D,T}
    rng, count = Xoshiro(23), 4prod(n)
    return map([1, 2]) do s
        ps = ParticleSet{D,T}(count; q = s, m = s^2)
        lattice = (4n[1], Base.tail(n)...)
        load_lattice!(ps, map(zero, lengths), lengths, lattice)
        fill!(ps.weight, prod(lengths) / (2s * count))
        ps.id .= ((s-1)*count+1):(s*count)
        if !(cold && s == 2)
            foreach(v -> v .= randn(rng, T, count) ./ 16, ps.v)
        end
        ps.v[1] .+= T((-1)^s / 8)
        return ps
    end
end

function cell_drag(T)
    n, lengths = (8, 8), (T(8), T(8))
    species = populations(n, lengths; cold = true)
    st = ElectronIonCellDrag(
        FourierGrid(n, lengths),
        species;
        mass = fill(T(0.25), n),
        velocity = ntuple(_ -> zeros(T, n), 3),
        thermal_energy = fill(T(0.5), n),
        dt = STEP,
        relaxation_rates = (1, 0.5),
        ion_heat_fraction = 3 / 8,
    )
    return st, species
end

# The same moving populations on a periodic Yee line. The scalar and
# tensor fluids drive Maxwell fields. The quasineutral run solves the
# differentiated current equation with field-aligned ion friction.
function mobile(name)
    n = 16
    g = YeeGrid((n,), (8.0,); boundaries = (:periodic,))
    species = populations(g.n, g.L)
    coefficient = (
        parallel = 1 / 8,
        perpendicular = 1 / 32,
        magnetic_scale = 0.5,
        reference_temperature = 1.0,
    )
    common = (; electron_mass = 0.25, electron_conductivity = coefficient)
    scalar = (; adiabatic_index = 5 / 3, electron_heat_flux_limit = 1 / 64)
    wave = [sinpi(2i / n) / 8 for i = 0:(n-1)]
    if name === :inertia
        rates = ((parallel = 1, perpendicular = 0.5), (parallel = 0.25, perpendicular = 0.5))
        model = QuasineutralInertialHybrid(
            g,
            species;
            common...,
            scalar...,
            shape = PCS(),
            collision_rates = rates,
            guide_field = 1.0,
            magnetic = (wave, zero(wave)),
            internal_energy = 0.75 .+ wave,
        )
        return (model,)
    end
    tensor = (
        ten_moment = true,
        electron_heat_flux_cap = 1 / 256,
        electron_isotropization_rate = 1 / 8,
        electron_gyrotropization_rate = (coefficient = 1 / 16, maximum_rate = 1 / 4),
    )
    closure = name === :tensor ? tensor : scalar
    model = YeeColdElectronFluid(
        g;
        common...,
        closure...,
        ion_charge = zeros(n),
        mobile_ions = species,
        ion_shape = YeeTriangularCloud(only(g.dx)),
    )
    fill!(model.density, 1.0)
    fill!(model.fields.B[1], 1.0)
    model.fields.B[2] .= wave
    if name === :tensor
        P = yee_electron_pressure_tensor(model)
        P[1] .= 0.5 .+ wave
        P[2] .= 0.625
        P[3] .= 0.75
        P[6] .= wave
    else
        model.internal_energy .= 0.75 .+ wave
    end
    return (init!(model),)
end

function build(name)
    haskey(CLOSURES, name) && return periodic(name)
    name === :drag && return cell_drag(Float64)
    name === :drag32 && return cell_drag(Float32)
    return mobile(name)
end

advance!(st::HybridStepper, ps) = step!(st, ps, STEP; NB = 2)
advance!(st::ElectronIonCellDrag, ps) = step!(st, ps)
advance!(st) = step!(st, STEP)
diagnose(st::ElectronIonCellDrag, ps) = electron_cell_drag_diagnostics(st)
diagnose(st::YeeColdElectronFluid) = yee_cold_electron_diagnostics(st)
diagnose(st::QuasineutralInertialHybrid) = quasineutral_inertial_diagnostics(st)
function diagnose(st::HybridStepper, species)
    closure = st.model.closure
    closure isa EvolvingCGLElectrons && return gyrotropic_electron_diagnostics(st)
    if closure isa Union{FaceFluxLimitedConductingElectrons,JointFaceFluxLimitedConductingElectrons}
        return face_flux_conduction_diagnostics(st)
    end
    if closure isa ConductingElectrons
        n = similar(st.fields.pe)
        density!(n, only(species), st.g, st.shape)
        return energy_budget(species, st.fields.B, n, closure, st.g; pe = st.fields.pe)
    end
    return electron_conduction_diagnostics(st, species)
end

cost(t) = (ms = 1000 * t.time, bytes = t.bytes)
function measure(name, directory)
    build(name)
    setup = @timed build(name)
    simulation = setup.value
    advance!(simulation...)
    steps = map(1:5) do _
        cost(@timed advance!(simulation...))
    end
    diagnose(simulation...)
    report = @timed diagnose(simulation...)
    println((; name, setup = cost(setup), steps, diagnostics = cost(report)))
    flush(stdout)
    path = joinpath(directory, string(name))
    save_checkpoint(path, simulation...)
    saved = @timed save_checkpoint(path, simulation...)
    load_checkpoint!(build(name)..., path)
    fresh = build(name)
    loaded = @timed load_checkpoint!(fresh..., path)
    file_bytes, peak_bytes = filesize(path), Sys.maxrss()
    println((; name, save = cost(saved), load = cost(loaded), file_bytes, peak_bytes))
    flush(stdout)
    serialize(path * ".diagnostics", report.value)
    archive_run(path * ".archive", simulation...; rng_seed = 23)
    advance!(simulation...)
    save_checkpoint(path * ".next", simulation...)
    return nothing
end

known(name) = Symbol(name) in CASES
if length(ARGS) >= 3 && ARGS[1] in ("measure", "replay") && all(known, ARGS[3:end])
    operation = ARGS[1] == "measure" ? measure : replay
    foreach(name -> operation(Symbol(name), ARGS[2]), ARGS[3:end])
elseif all(known, ARGS)
    compare(isempty(ARGS) ? collect(string.(CASES)) : ARGS; dt = STEP)
else
    error("Usage: electron_transport_steps.jl [NAME...] with names $CASES")
end
