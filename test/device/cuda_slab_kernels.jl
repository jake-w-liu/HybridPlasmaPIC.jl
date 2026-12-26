# Exercise each rank-local kernel on physical device memory, independently
# of transport. The public stepper still requires distinct GPUs per node.
using HybridPlasmaPIC, Test
import CUDA
CUDA.functional() || error("This test needs an NVIDIA GPU")
CUDA.allowscalar(false)
const K = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
dev(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)

function launch!(f, args...)
    status = dev(zeros(Int64, 3))
    CUDA.@cuda fastmath = false threads = 64 blocks = 1 f(status, args...)
    return Array(status)
end

function slab_weight(shape, r)
    r = abs(r)
    shape isa CIC && return max(0.0, 1 - r)
    return r < 0.5 ? 0.75 - r^2 : max(0.0, 1.5 - r)^2 / 2
end

@testset "Two-cell CUDA slab with $shape" for shape in (CIC(), TSC())
    # Ties at both even and odd centers, a periodic exit and a right exit.
    positions = [1 / 8, 1 / 2, 3 / 2, 15 / 8]
    weights = [1 / 2, 1.0, 2.0, 4.0]
    x, w = dev(positions), dev(weights)
    geo = (8.0, 1.0, 8, 1, 2, shape)
    counts = dev(zeros(Int64, 2))
    @test all(iszero, launch!(K._dcp_owned!, x, geo..., counts, 4))
    @test Array(counts) == [2, 2]
    @test launch!(K._dcp_owned!, dev([2.0]), geo..., counts, 1) == [1, 1, 1]
    @test Array(counts) == [2, 2]
    nodes = shape isa CIC ? (0:2) : (-1:3)
    reference =
        [-sum(slab_weight(shape, y - j) * a for (y, a) in zip(positions, weights)) for j in nodes]
    rho = dev(zeros(length(nodes)))
    @test all(iszero, launch!(K._dcp_charge!, rho, x, w, -1.0, geo..., 4))
    @test Array(rho) == reference
    @test sum(rho) == -sum(weights)
    owned = dev(zeros(2))
    if shape isa CIC
        @test all(iszero, launch!(K._dcp_close_charge!, owned, rho, -1 / 8, 1 / 4, 2))
        @test Array(owned) == reference[1:2] + [1 / 8, 1 / 4]
    else
        # Both incoming halos contribute to the last owned node.
        @test all(
            iszero,
            launch!(K._dcp_close_tsc_charge!, owned, rho, (-1 / 8, -1 / 2), -1 / 16, 1 / 4, 2),
        )
        @test Array(owned) == reference[2:3] + [1 / 8, -5 / 16]
    end
    E = dev([1 / 2, 3 / 2])
    halo = (-1 / 2, 5 / 2)
    v = dev(zeros(4))
    @test all(iszero, launch!(K._dcp_finish!, v, x, E, -0.5, geo..., halo, 4))
    @test Array(v) == -0.5 .* (shape isa CIC ? [0.5, 0.5, 1.5, 1.5] : positions)
    vn = dev([-0.25, 0.0, 0.0, 0.25])
    xn = similar(x)
    masks = ntuple(_ -> dev(zeros(Int32, 4)), 3)
    @test all(iszero, launch!(K._dcp_drift!, xn, v, masks, x, vn, E, 0.0, 1.0, geo..., halo, 4))
    @test Array(xn) == [63 / 8, 1 / 2, 3 / 2, 17 / 8]
    @test Array(v) == Array(vn)
    @test map(Array, masks) == ([0, 1, 1, 0], [1, 0, 0, 0], [0, 0, 0, 1])
    scan = map(cumsum, masks)
    send = ntuple(_ -> dev(zeros(UInt64, 7)), 2)
    id = dev(UInt64[2^53+1, 1, 2, typemax(UInt64)])
    tag = dev(UInt32[typemax(UInt32), 0, 3, 4])
    src = (xn, v, dev([-0.0, 1.0, -2.0, 3.0]), dev([1.0, -0.0, 2.0, -0.0]), w, id, tag)
    dest = map(similar, src)
    @test all(iszero, launch!(K._dcp_pack!, send, masks, scan, src..., 4))
    @test all(iszero, launch!(K._dcp_keep!, dest, masks, scan, src..., 4))
    for i = 1:2
        @test all(iszero, launch!(K._dcp_unpack!, dest, send[i], 1 + i, 1))
    end
    for c = 1:7
        @test isequal(Array(dest[c]), Array(src[c])[[2, 3, 1, 4]])
    end
    corrupt = Array(send[1])
    corrupt[7] = UInt64(1) << 32
    @test launch!(K._dcp_unpack!, dest, dev(corrupt), 0, 1) == [1, 1, 7]
    for c = 1:7
        @test isequal(Array(dest[c]), Array(src[c])[[2, 3, 1, 4]])
    end
    @test launch!(K._dcp_drift!, xn, v, masks, x, dev([0.5]), E, 0.0, 1.0, geo..., halo, 1) ==
          [4, 1, 2]
end

@testset "Device prefix sum and periodic Gauss residual" begin
    ρ = [1.0, 2.0, -3.0, 0.0, 1.5, 3.0, -0.5, 4.0]
    field = Float64[]
    prefix = 0.0
    dx = 0.25
    for slab in (1:3, 4:5, 6:8)
        q = dev(ρ[slab])
        buf = similar(q)
        @test all(iszero, launch!(K._dcp_scaled_sum_input!, buf, q, 8, length(q)))
        @test Array(buf) == ρ[slab] / 8
        @test all(iszero, launch!(K._dcp_gauss_increment!, buf, q, 1.0, dx, length(q)))
        E = cumsum(buf)
        @test all(iszero, launch!(K._dcp_close_prefix!, E, first(slab), 8, prefix, 0.0, length(q)))
        append!(field, Array(E))
        prefix += sum(buf)
    end
    @test field[end] == prefix == 0.0
    E = dev(field)
    @test all(iszero, launch!(K._dcp_field_mean!, E, sum(E) / 8, 8))
    @test iszero(sum(E))
    @test (Array(E) - circshift(Array(E), 1)) / dx == ρ .- 1.0
    # A nonzero tail correction must use global indices on the last slab.
    E = dev([1.0, 2.0, 3.0])
    @test all(iszero, launch!(K._dcp_close_prefix!, E, 6, 8, -2.0, 1.0, 3))
    @test Array(E) == [-1.75, -0.875, 0.0]
end
