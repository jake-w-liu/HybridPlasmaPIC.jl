using HybridPlasmaPIC, Test, Serialization
import CUDA, MPI
const H = HybridPlasmaPIC
const E = Base.get_extension(H, :HybridPlasmaPICCUDAExt)

# The reader only needs host geometry and the MPI communicator. Keep the
# production collective failure protocol, without constructing a GPU stepper.
struct HostReader{C,S}
    comm::MPI.Comm
    rank::Int
    size::Int
    configuration::C
    layout::Vector{Int}
    slab::E._DCPSlab
    photo_stock::S
end

function HostReader(comm, configuration, layout; photo_stock = nothing)
    rank, ranks = Int(MPI.Comm_rank(comm)), Int(MPI.Comm_size(comm))
    slab = E._dcp_slab(layout, rank, ranks)
    return HostReader(comm, rank, ranks, configuration, layout, slab, photo_stock)
end

E._dcp_stage(f, reader::HostReader, label) = E._dcp_stage(f, reader.comm, label)
H.ensure_mpi_initialized!()
@assert MPI.Comm_size(MPI.COMM_WORLD) == 1
println("Julia ", VERSION, " MPI.jl ", pkgversion(MPI), " ", MPI.Get_library_version())
function measure(issued)
    capacity = 2issued
    source = (; capacity, hazard = 1.0, birth_limit = issued)
    records = Tuple{Float64,UInt64}[(Float64(i), UInt64(i)) for i = 1:capacity]
    cfg = (; photoionization = source, dt = 1.0, n = (16,))
    r = HostReader(MPI.COMM_SELF, cfg, [16]; photo_stock = (lifetimes = records,))
    ids(s) = UInt64[UInt64(2(k - 1) + s) for k = 1:issued]
    pops = [(id = ids(1),), (id = ids(2),)]
    phase = (
        initial_counts = (0, 0),
        initial_max_id = UInt64(0),
        born = issued,
        last_born = 1,
        last_opening = Float64(issued - 1),
    )
    latest() = E._dcp_photo_issued(r, pops, phase, records, Float64(issued))
    latest()
    stage = @timed latest()
    @assert all(m -> count(!iszero, m) == 1 && m[end] == 1, stage.value)
    println((;
        issued,
        capacity,
        rows = 2issued,
        elapsed = stage.time,
        allocated_bytes = stage.bytes,
        bytes_per_product = stage.bytes / (2issued),
    ))
end
try
    foreach(measure, (1024, 16384, 262144))
finally
    MPI.Finalize()
end
