# Time and allocation of one step of the distributed hybrid model for every kind of electrons,
# with a digest of the final state. One rank also measures the serial model with the same
# plasma and prints a profile of the source lines of the distributed one.
#
#   mpiexec -n RANKS julia --threads=1 --project=ENVIRONMENT \
#       benchmark/pencil_hybrid_step.jl
#
# Times are observations without a gate.
import MPI
using HybridPlasmaPIC, PencilArrays, PencilFFTs, Profile
using Random: Xoshiro

const N, LENGTHS = (16, 16, 16), (8.0, 8.0, 8.0)
const PER_CELL, SAMPLES, STEP, SUBCYCLES = 4, 3, 1 / 128, 2
# A profile of this many seconds shows every source line above two percent.
const PROFILE_SECONDS, PROFILE_INTERVAL = 3.0, 1e-3

const ALONG = (κ_parallel = 0.05, κ_perpendicular = 0.01)
const CASES = (
    isothermal = (IsothermalElectrons(0.3), (;)),
    adiabatic = (EvolvingElectrons(5 / 3), (;)),
    resistive = (TransportElectrons(5 / 3), (; η = 0.01)),
    conducting = (ConductingElectrons(5 / 3; κ = 0.05), (;)),
    aligned = (FieldAlignedConductingElectrons(5 / 3; ALONG...), (;)),
    capped = (
        FieldAlignedFluxLimitedConductingElectrons(5 / 3; ALONG..., electron_mass = 0.1),
        (; η = 0.01),
    ),
    gyrotropic = (EvolvingCGLElectrons(0.1), (;)),
)

# The same thermal ions on every rank, of which each rank keeps its part.
function ions(comm)
    rng, count = Xoshiro(1), PER_CELL * prod(N)
    ps = ParticleSet{3,Float64}(count; q = 1.0, m = 1.0)
    load_lattice!(ps, (0.0, 0.0, 0.0), LENGTHS, (PER_CELL * N[1], N[2], N[3]))
    foreach(v -> v .= randn(rng, count) ./ 4, ps.v)
    ps.weight .= prod(LENGTHS) / count
    keep = (MPI.Comm_rank(comm)+1):MPI.Comm_size(comm):count
    return [HybridPlasmaPIC._subset_particles(ps, keep)]
end

# Waves of the magnetic field without divergence, and of the pressure.
wave(c, I) =
    c == 1 ? 0.5 + sinpi(2 * (I[2] - 1) / N[2]) / 8 :
    c == 2 ? cospi(2 * (I[3] - 1) / N[3]) / 8 : 0.5 + sinpi(2 * (I[1] - 1) / N[1]) / 8
heat(I) = 0.3 + sinpi(2 * (I[1] - 1) / N[1]) / 16 + cospi(2 * (I[2] - 1) / N[2]) / 16

entries(field) = PencilArrays.global_view(field)
entries(field::Array) = field
function fill_fields!(magnetic, pressures)
    for (c, field) in enumerate(magnetic), I in CartesianIndices(entries(field))
        entries(field)[I] = wave(c, Tuple(I))
    end
    for field in pressures, I in CartesianIndices(entries(field))
        entries(field)[I] = heat(Tuple(I))
    end
    return nothing
end
stored_pressures(model, closure) =
    closure isa EvolvingCGLElectrons ? Tuple(gyrotropic_electron_pressures(model)) :
    (model.fields.pe,)

# Wall time and allocated bytes of the slowest rank, after one warm-up call.
function observe(operation, comm)
    operation()
    samples = map(1:SAMPLES) do _
        MPI.Barrier(comm)
        sample = @timed operation()
        MPI.Allreduce([sample.time, Float64(sample.bytes)], max, comm)
    end
    sort!(samples; by = first)
    return (ms = 1e3 * samples[(end+1)÷2][1], mb = minimum(last, samples) / 1e6)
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
        mincount = round(Int, PROFILE_SECONDS / PROFILE_INTERVAL / 50),
    )
    return nothing
end

# The digest combines the bits of the particles and fields of all ranks.
function digest(model, closure, comm)
    fields = (model.fields.B..., model.fields.E..., stored_pressures(model, closure)...)
    mine = hash([map(ps -> (ps.id, ps.x, ps.v), model.owners), map(f -> vec(parent(f)), fields)])
    all_ranks = MPI.Allgather(UInt64(mine), comm)
    return string(hash(all_ranks); base = 16, pad = 16)
end

function measure(name, closure, physics, comm)
    root, ranks = MPI.Comm_rank(comm) == 0, MPI.Comm_size(comm)
    model = HybridModel(closure; nfloor = 0.05, physics...)
    species = ions(comm)
    st = distributed_hybrid(distributed_fourier_grid(N, LENGTHS; comm), species, model)
    fill_fields!(st.fields.B, stored_pressures(st, closure))
    init!(st, species)
    operation() = step!(st, species, STEP; NB = SUBCYCLES)
    sample = observe(operation, comm)
    result = digest(st, closure, comm)
    root && println((; name, ranks, sample..., digest = result))
    if ranks == 1
        whole = ions(comm)
        serial = HybridStepper(FourierGrid(N, LENGTHS), model, CIC(), 0)
        fill_fields!(serial.fields.B, stored_pressures(serial, closure))
        init!(serial, whole)
        sample = observe(() -> step!(serial, whole, STEP; NB = SUBCYCLES), comm)
        println((; name, ranks = :serial, sample...))
        show_profile(name, operation)
    end
    root && flush(stdout)
    return nothing
end

MPI.Init()
for (name, (closure, physics)) in pairs(CASES)
    measure(name, closure, physics, MPI.COMM_WORLD)
end
