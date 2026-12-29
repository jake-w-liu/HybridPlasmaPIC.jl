# Rank-local work on one real NVIDIA device. No MPI transport or simulated ranks.
using HybridPlasmaPIC
import CUDA
CUDA.functional() || error("Physical NVIDIA GPU required")
CUDA.allowscalar(false)
const K = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)

function profile_charge(T, shape, markers)
    cells = 512
    occupancy = markers ÷ cells
    @assert occupancy * cells == markers
    geom = (T(cells), one(T), cells, 1, cells, shape)
    state = (status = K._CHStatus(undef, 3), stream = CUDA.stream())
    # Both quarter-cell offsets occur equally often in every cell.
    x = K._ch_device_vector(T[i % cells + (isodd(i ÷ cells) ? 0.25 : 0.75) for i = 0:markers-1])
    w = K._ch_device_vector(fill(T(1 / 1024), markers))
    halo = similar(x, cells + (shape isa CIC ? 1 : 3))
    function scatter!()
        fill!(halo, zero(T))
        K._ch_launch!(state, "slab deposit", K._dcp_charge!, markers, halo, x, w, -one(T), geom...)
    end
    function verify()
        q = Array(halo)
        @assert eltype(q) === T
        if shape isa CIC
            q[1] += q[end]
            owned = q[1:cells]
        else
            q[2] += q[end-1]
            q[3] += q[end]
            q[end-2] += q[1]
            owned = q[2:end-2]
        end
        @assert length(owned) == cells && all(==(-occupancy / 1024), owned)
    end
    scatter!()
    verify()
    runs = 31
    seconds = zeros(runs)
    bytes = zeros(Int, runs)
    for i = 1:runs
        trial = @timed scatter!()
        seconds[i] = trial.time
        bytes[i] = trial.bytes
        verify()
    end
    mid = cld(runs, 2)
    println((;
        T,
        shape = nameof(typeof(shape)),
        cells,
        markers,
        runs,
        device_input_bytes = sizeof(x) + sizeof(w),
        charge_bytes = sizeof(halo),
        median_host_bytes = sort!(bytes)[mid],
        median_us = 1e6 * sort!(seconds)[mid],
    ))
end

function profile_packets(T, markers)
    state = (status = K._CHStatus(undef, 3), stream = CUDA.stream())
    x = K._ch_device_vector(T.(1:markers))
    vx = K._ch_device_vector(fill(-zero(T), markers))
    ids = K._ch_device_vector([typemax(UInt64) - UInt64(i) for i = 1:markers])
    tags = K._ch_device_vector([typemax(UInt32) - UInt32(i) for i = 1:markers])
    mask = K._ch_device_vector(fill(Int32(1), markers))
    scan = K._ch_device_vector(Int32.(1:markers))
    stride = T === Float64 ? 8 : 5
    packets = K._CHI(undef, markers * stride)
    function pack!()
        K._ch_launch!(
            state,
            "slab packet",
            K._dcp_pack_routed!,
            markers,
            packets,
            mask,
            scan,
            mask,
            x,
            vx,
            x,
            vx,
            x,
            ids,
            tags,
        )
    end
    pack!()
    raw = Array(packets)
    for (i, row) in enumerate(eachcol(reshape(raw, stride, :)))
        @assert row[end] == 1
        if T === Float64
            @assert isequal(reinterpret(T, row[1:5]), T[i, -0.0, i, -0.0, i])
            @assert row[6] == typemax(UInt64) - UInt64(i)
            @assert row[7] == typemax(UInt32) - UInt32(i)
        else
            @assert isequal(reinterpret(T, row[1:3])[1:5], T[i, -0.0, i, -0.0, i])
            @assert row[4] == typemax(UInt64) - UInt64(i)
            @assert row[3] >> 32 == typemax(UInt32) - UInt32(i)
        end
    end
    times = [(@elapsed pack!()) for _ = 1:31]
    println((;
        T,
        markers,
        downloaded_packet_bytes = sizeof(raw),
        payload_bytes = sizeof(raw) - 8markers,
        median_pack_us = 1e6 * sort!(times)[16],
    ))
end

println((; julia = VERSION, cuda = pkgversion(CUDA), name = CUDA.name(CUDA.device())))
for T in (Float64, Float32), markers in (16384, 131072)
    for shape in (CIC(), TSC())
        profile_charge(T, shape, markers)
    end
    profile_packets(T, markers)
end
