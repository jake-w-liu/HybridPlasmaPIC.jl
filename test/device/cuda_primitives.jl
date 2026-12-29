# Tensor coupling against a sum over periodic images of an infinite spline.
using HybridPlasmaPIC, Test
import CUDA
CUDA.functional() || error("This test needs an NVIDIA GPU")
CUDA.allowscalar(false)
const K = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
dev(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)

function image_weight(shape, x, j, n)
    shape isa NGP && return Float64(mod(floor(Int, x) + (x - floor(x) >= 0.5), n) == j)
    return sum(-1:1) do turn
        r = abs(x - j - turn * n)
        shape isa CIC && return max(0.0, 1 - r)
        shape isa TSC && return r <= 0.5 ? 0.75 - r * r : max(0, 1.5 - r)^2 / 2
        return r <= 1 ? 2 / 3 - r * r + r^3 / 2 : max(0, 2 - r)^3 / 6
    end
end

function tensors(T, shape, k)
    n = (5, 2, 3)
    axes = ntuple(3) do d
        values =
            T[0, prevfloat(T(0.5)), 0.5, nextfloat(T(0.5)), n[d]-0.5, prevfloat(T(n[d])), 0.125]
        T[values[mod1(i * d, 7)] for i = 1:k]
    end
    v = ntuple(c -> T[(mod(i + c, 11) - 5) / 8 for i = 1:k], 3)
    weights = T[mod(i, 9) / 8 for i = 1:k]
    field = ntuple(c -> [T((I[1] + c * I[2] - I[3]) / 8) for I in CartesianIndices(n)], 3)
    ref = ntuple(_ -> zeros(Float64, n), 4)
    expected = ntuple(_ -> zeros(Float64, k), 3)
    for p = 1:k, I in CartesianIndices(n)
        w = prod(d -> image_weight(shape, Float64(axes[d][p]), I[d] - 1, n[d]), 1:3)
        ref[1][I] += w * weights[p]
        for c = 1:3
            expected[c][p] += w * field[c][I]
            ref[c+1][I] += w * weights[p] * v[c][p]
        end
    end
    dx = ntuple(_ -> one(T), 3)
    x = map(dev, axes)
    gathered = ntuple(_ -> dev(zeros(T, k)), 3)
    raw = ntuple(_ -> dev(zeros(Float64, n)), 4)
    status = dev(zeros(Int64, 3))
    # Include an extra thread block when k is exactly a multiple of the block size.
    blocks = div(k, 256) + 1
    CUDA.@cuda fastmath = false threads = 256 blocks = blocks K._cx_gather!(
        status,
        gathered,
        map(dev, field),
        x,
        dx,
        n,
        shape,
        k,
    )
    CUDA.@cuda fastmath = false threads = 256 blocks = blocks K._cx_deposit!(
        status,
        raw,
        x,
        map(dev, v),
        dev(weights),
        dx,
        n,
        shape,
        k,
    )
    @test all(iszero, Array(status))
    samples = map(Array, gathered)
    cells = map(Array, raw)
    for c = 1:3
        @test maximum(abs, samples[c] .- expected[c]; init = 0.0) <= 32eps(T)
        work = sum(Float64.(weights) .* v[c] .* samples[c])
        @test abs(work - sum(cells[c+1] .* field[c])) <= 64eps(T) * max(1, sum(weights))
    end
    for c = 1:4
        @test maximum(abs, cells[c] .- ref[c]) <= 64eps(T) * max(1, maximum(abs, ref[c]))
    end
    @test abs(sum(cells[1]) - sum(Float64.(weights))) <= 32eps(T) * max(1, sum(weights))
end

@testset "Spline support and work $T $shape" for T in (Float32, Float64),
    shape in (NGP(), CIC(), TSC(), PCS())

    for k in (0, 1, 255, 256, 257, 511, 512, 513)
        tensors(T, shape, k)
    end
end

@testset "Float32 PCS corner work and final gather range" begin
    # Only the uppermost corner of the tensor support has a field. Each
    # weight is normal but their product rounds to zero in Float32.
    n = (5, 5, 5)
    dx = (1.0f0, 1.0f0, 1.0f0)
    offset = Float32(2.0^-16)
    tail = (Float64(offset)^3 / 6)^3
    @test iszero(Float32(tail))
    x = ntuple(_ -> dev([offset]), 3)
    v = ntuple(_ -> dev(Float32[1]), 3)
    weight = Float32(2.0^60)
    raw = ntuple(_ -> dev(zeros(Float64, n)), 4)
    status = dev(zeros(Int64, 3))
    CUDA.@cuda fastmath = false threads = 256 K._cx_deposit!(
        status,
        raw,
        x,
        v,
        dev([weight]),
        dx,
        n,
        PCS(),
        1,
    )
    @test all(iszero, Array(status))
    momentum = Array(raw[2])[3, 3, 3]
    @test momentum ≈ weight * tail rtol = 4eps(Float32)
    out = ntuple(_ -> dev(zeros(Float32, 1)), 3)
    field = ntuple(_ -> zeros(Float32, n), 3)
    for strength in Float32[1, 2.0^12, 2.0^92, -2.0^92, 0]
        field[1][3, 3, 3] = strength
        fill!(status, 0)
        CUDA.@cuda fastmath = false threads = 256 K._cx_gather!(
            status,
            out,
            map(dev, field),
            x,
            dx,
            n,
            PCS(),
            1,
        )
        expected = strength * tail
        if 0 < abs(expected) < floatmin(Float32)
            @test Array(status) == [3, 1, 1]
        else
            @test all(iszero, Array(status))
            gathered = only(Array(out[1]))
            @test gathered ≈ expected rtol = 4eps(Float32)
            @test weight * gathered ≈ momentum * strength rtol = eps(Float32)
        end
    end
end

@testset "Float64 PCS products at the edge of the exponent range" for power in (-119, -116)
    n = (5, 5, 5)
    dx = (1.0, 1.0, 1.0)
    offset = 2.0^power
    tail = (BigFloat(offset)^3 / 6)^3
    @test Float64(tail) < floatmin(Float64)
    x = ntuple(_ -> dev([offset]), 3)
    v = ntuple(_ -> dev(Float64[1]), 3)
    weight = 2.0^200
    raw = ntuple(_ -> dev(zeros(Float64, n)), 4)
    status = dev(zeros(Int64, 3))
    CUDA.@cuda fastmath = false threads = 256 K._cx_deposit!(
        status,
        raw,
        x,
        v,
        dev([weight]),
        dx,
        n,
        PCS(),
        1,
    )
    @test all(iszero, Array(status))
    grid = Array(raw[2])[3, 3, 3]
    @test grid ≈ Float64(weight * tail) rtol = 8eps(Float64)
    out = ntuple(_ -> dev(zeros(1)), 3)
    field = ntuple(_ -> zeros(n), 3)
    strength = 2.0^890
    field[1][3, 3, 3] = strength
    CUDA.@cuda fastmath = false threads = 256 K._cx_gather!(
        status,
        out,
        map(dev, field),
        x,
        dx,
        n,
        PCS(),
        1,
    )
    @test all(iszero, Array(status))
    sampled = only(Array(out[1]))
    @test sampled ≈ Float64(strength * tail) rtol = 8eps(Float64)
    @test weight * sampled ≈ grid * strength rtol = 8eps(Float64)
    # A much weaker field can leave the same contribution outside
    # Float64 range even after multiplying the field first.
    field[1][3, 3, 3] = 0x1p-40
    CUDA.@cuda fastmath = false threads = 256 K._cx_gather!(
        status,
        out,
        map(dev, field),
        x,
        dx,
        n,
        PCS(),
        1,
    )
    @test Array(status) == [3, 1, 1]
    fill!(status, 0)
    # The same stencil with unit weight has an unrepresentable contribution.
    CUDA.@cuda fastmath = false threads = 256 K._cx_deposit!(
        status,
        raw,
        x,
        v,
        dev([1.0]),
        dx,
        n,
        PCS(),
        1,
    )
    @test Array(status) == [5, 1, 1]
end

@testset "Independent CUDA storage roles" begin
    distinct = Any[dev(zeros(Float64, 0)) for _ = 1:32]
    @test isnothing(K._ch_independent(distinct))
    @test_throws ArgumentError K._ch_independent([distinct; Any[distinct[1]]])
    owner = dev(zeros(Float32, 64))
    @test_throws ArgumentError K._ch_independent((owner, reinterpret(UInt32, owner)))
    @test_throws ArgumentError K._ch_independent((owner, view(owner, 2:15)))
    @test_throws ArgumentError K._ch_independent((view(owner, 1:20), view(owner, 21:40)))
end

# Use real launch coordinates on the last hardware block, even for the
# inactive lanes just beyond the stored count. The output is indexed by
# the lane alone, so a bad global index cannot corrupt the test buffer.
function capture_last_block!(indices, active, count)
    if CUDA.blockIdx().x == CUDA.gridDim().x
        lane = Int(CUDA.threadIdx().x)
        i = K._ch_index()
        @inbounds indices[lane], active[lane] = i, Int32(i <= count)
    end
    return nothing
end

function large_chart!(status, indices, weights, shape, x, n)
    p = K._ch_index()
    if p <= length(x)
        stencil = K._cx_stencil(status, shape, (x,), p, (one(eltype(x)),), (n,))
        base, row = first(stencil)
        @inbounds for j in eachindex(row)
            indices[j, p] = HybridPlasmaPIC._wrapped_cell(base + j - 1, n)
            weights[j, p] = row[j]
        end
    end
    return nothing
end

@testset "Last CUDA block and periodic spline anchors near the index limit" begin
    count = K._CH_INDEX_LIMIT
    indices = dev(zeros(Int64, 256))
    active = dev(zeros(Int32, 256))
    blocks = cld(count, 256)
    CUDA.@cuda threads = 256 blocks = blocks capture_last_block!(indices, active, count)
    expected = collect((256blocks-255):(256blocks))
    @test Array(indices) == expected
    @test last(expected) == Int64(typemax(Int32)) + 1
    @test Array(active) == Int32.(expected .<= count)
    for T in (Float32, Float64), shape in (NGP(), CIC(), TSC(), PCS())
        n = T === Float32 ? Int(maxintfloat(T)) : count
        x = T[0, 1/2, n-2, prevfloat(T(n))]
        if T === Float64
            append!(x, [n - 1 / 2, n - 1 / 4])
        end
        status = dev(zeros(Int64, 3))
        w = HybridPlasmaPIC.width(shape)
        ids = dev(zeros(Int64, w, length(x)))
        weights = dev(zeros(T, w, length(x)))
        CUDA.@cuda fastmath = false threads = 32 large_chart!(
            status,
            ids,
            weights,
            shape,
            dev(x),
            n,
        )
        @test all(iszero, Array(status))
        nodes = Array(ids)
        values = Array(weights)
        for j in eachindex(x)
            @test all(i -> 1 <= i <= n, nodes[:, j])
            @test sum(values[:, j]) ≈ 1 atol = 4eps(T)
            for c = 1:w
                # Subtract the integral anchor first. Adding a full large
                # period to the coordinate can absorb its fractional part.
                a = floor(Int, x[j])
                u = (Float64(x[j]) - a) + 4
                # First lift the node through the physical period n. The
                # reduced eight-node reference has a different period.
                delta = mod(nodes[c, j] - 1 - a + 2, n) - 2
                @test -1 <= delta <= 2
                ref = image_weight(shape, u, delta + 4, 8)
                @test values[c, j] ≈ ref atol = 4eps(T)
            end
        end
    end
end

# The Float64 D1 solver has its own stencil, scatter and gather. Check
# integrated charge and work after the solver's volume and charge kernels.
function line_work(n, shape, k)
    dx = 5 / 4
    L = dx * n
    field = ntuple(c -> [(2j + 3c) / 32 for j = 1:n], 3)
    E = map(dev, field)
    moments = ntuple(_ -> dev(zeros(n)), 4)
    status = dev(zeros(Int64, 3))
    reference = ntuple(_ -> zeros(n), 4)
    work, scale = zeros(3), zeros(3)
    charge = 0.0
    for (s, (q, count)) in enumerate(((1.0, k), (2.0, k ÷ 2), (3.0, 0)))
        grid = (0.0, 1 / 8, 1 / 2, n - 3 / 8, n - 1 / 2, n - 1 / 8, 1.0)
        x = [dx * grid[mod1(i * s, length(grid))] for i = 1:count]
        w = [(i % 5 + 1) / 8 for i = 1:count]
        v = ntuple(c -> [((i + c * s) % 13 - 4) / 16 for i = 1:count], 3)
        raw = ntuple(_ -> dev(zeros(n)), 4)
        samples = ntuple(_ -> dev(zeros(count)), 3)
        blocks = count ÷ 256 + 1
        pos = dev(x)
        CUDA.@cuda fastmath = false threads = 256 blocks = blocks K._ch_gather!(
            status,
            samples,
            E,
            pos,
            L,
            dx,
            n,
            shape,
            count,
        )
        CUDA.@cuda fastmath = false threads = 256 blocks = blocks K._ch_deposit!(
            status,
            raw,
            pos,
            map(dev, v),
            dev(w),
            L,
            dx,
            n,
            shape,
            count,
        )
        CUDA.@cuda fastmath = false threads = 32 K._ch_accumulate!(status, moments, raw, q, dx, n)
        gathered = map(Array, samples)
        expected = ntuple(_ -> zeros(count), 3)
        charge += q * sum(w)
        for i = 1:count, j = 1:n
            basis = image_weight(shape, x[i] / dx, j - 1, n)
            reference[1][j] += q * w[i] * basis
            for c = 1:3
                expected[c][i] += basis * field[c][j]
                reference[c+1][j] += q * w[i] * v[c][i] * basis
            end
        end
        for c = 1:3
            @test gathered[c] == expected[c]
            terms = q .* w .* v[c] .* gathered[c]
            work[c] += sum(terms)
            scale[c] += sum(abs, terms)
        end
    end
    @test all(iszero, Array(status))
    cells = map(Array, moments)
    for c = 1:4
        @test maximum(abs, dx .* cells[c] .- reference[c]) <=
              32eps(Float64) * max(1, maximum(abs, reference[c]))
    end
    @test abs(dx * sum(cells[1]) - charge) <= 32eps(Float64) * max(1, charge)
    for c = 1:3
        integrated = dx * sum(cells[c+1] .* field[c])
        @test abs(integrated - work[c]) <= 64eps(Float64) * max(1, scale[c])
    end
end

@testset "D1 charge and particle work $n $shape" for n in (2, 7), shape in (CIC(), TSC())
    for k in (0, 1, 255, 256, 257, 513)
        line_work(n, shape, k)
    end
end

# Test the rotation as an implicit midpoint equation, independently of the
# implementation's two cross products. Use distinct kick and drift intervals.
function check_cuda_motion(T, count, D)
    kick, h, qm = T(3 / 32), T(1 / 8), T(2)
    hk = qm * kick / 2
    L = T[3, 5, 7]
    row(d, p) = T(mod(5p + 3d, 17) - 8) / 8
    x = ntuple(d -> [T(mod(p + 3d, 8)) * L[d] / 8 for p = 1:count], D)
    v = ntuple(d -> [row(d, p) for p = 1:count], 3)
    E = ntuple(d -> [row(d, p + 1) / 4 for p = 1:count], 3)
    B = ntuple(d -> [row(d, p + 2) / 2 for p = 1:count], 3)
    # Exact seams, signed multi-turn paths, and very large represented
    # coordinates. All other lanes exercise nonuniform electric and magnetic fields.
    for p = 1:min(5, count), d = 1:3
        E[d][p] = B[d][p] = zero(T)
        d <= D && (x[d][p] = p == 1 ? L[d] / 2 : zero(T))
        v[d][p] = (L[d] / (2h), -T(19), T(337), -maxintfloat(T), zero(T))[p]
    end
    xd, vd, ed, bd = map(a -> map(dev, a), (x, v, E, B))
    status = dev(zeros(Int64, 3))
    new_arrays(k) = ntuple(_ -> dev(fill(T(NaN), count + 3)), k)
    endpoint, mid, velocity = new_arrays(D), new_arrays(D), new_arrays(3)
    blocks = max(1, cld(count, 256))
    if D == 1
        CUDA.@cuda fastmath = false threads = 256 blocks = blocks K._ch_boris_drift!(
            status,
            endpoint[1],
            velocity,
            mid[1],
            xd[1],
            vd,
            ed,
            bd,
            qm,
            kick,
            h,
            L[1],
            count,
        )
    else
        CUDA.@cuda fastmath = false threads = 256 blocks = blocks K._cx_boris!(
            status,
            endpoint,
            velocity,
            mid,
            xd,
            vd,
            ed,
            bd,
            qm,
            kick,
            h,
            Tuple(L),
            nothing,
            count,
        )
    end
    CUDA.synchronize()
    @test all(iszero, Array(status))
    y, half, u = map(a -> map(Array, a), (endpoint, mid, velocity))
    @test all(a -> all(isnan, a[count+1:end]), (y..., half..., u...))
    function residual(p, sign, electric)
        speed = map((a, b) -> (Float64(a[p]) + Float64(b[p])) / 2, v, u)
        maximum(1:3) do d
            j, k = mod1(d + 1, 3), mod1(d + 2, 3)
            cross = speed[j] * B[k][p] - speed[k] * B[j][p]
            abs(Float64(u[d][p]) - v[d][p] - qm * kick * (electric * E[d][p] + sign * cross))
        end
    end
    @test all(p -> residual(p, 1, 1) <= 64eps(T), 1:count)
    if count > 6
        @test maximum(p -> residual(p, -1, 1), 1:count) > 0.01
        @test maximum(p -> residual(p, 1, 0), 1:count) > 0.01
    end
    for (a, interval) in ((half, h / 2), (y, h)), d = 1:D
        expected = map(1:count) do p
            # Native drift rounds its product and sum before wrapping. Compute
            # the periodic image of that represented number as an exact rational.
            position = x[d][p] + T(interval * u[d][p])
            z = T(mod(Rational{BigInt}(position), Rational{BigInt}(L[d])))
            z == L[d] ? zero(T) : z
        end
        @test a[d][1:count] == expected
        @test all(z -> 0 <= z < L[d], a[d][1:count])
    end
    count == 0 && return
    for mode in (Val(:boris), Val(:euler))
        scales = new_arrays(4)
        CUDA.@cuda fastmath = false threads = 256 blocks = blocks K._ch_scales!(
            status,
            scales,
            vd,
            ed,
            bd,
            hk,
            mode,
            count,
        )
        CUDA.synchronize()
        @test all(iszero, Array(status))
        maxima = map((v, E, B)) do arrays
            [maximum(a -> abs(a[p]), arrays) for p = 1:count]
        end
        s = map(maxima[1], maxima[2]) do speed, field
            a = mode == Val(:boris) ? max(speed, hk * field) : iszero(speed) ? hk * field : speed
            iszero(a) ? T(Inf) : a
        end
        for (i, values) in enumerate((maxima..., s))
            stored = Array(scales[i])
            @test stored[1:count] == values && all(isnan, stored[count+1:end])
            reduceop = i == 4 ? minimum : maximum
            @test reduceop(view(scales[i], 1:count)) == reduceop(values)
        end
    end
    if count >= 257
        B[3][257] = T(Inf)
        copyto!(bd[3], B[3])
        scales = new_arrays(4)
        CUDA.@cuda fastmath = false threads = 256 blocks = blocks K._ch_scales!(
            status,
            scales,
            vd,
            ed,
            bd,
            hk,
            Val(:boris),
            count,
        )
        CUDA.synchronize()
        @test Array(status) == [4, 257, 0]
    end
end

@testset "Boris, winding and motion reductions $D $T" for (D, T) in
                                                          ((1, Float64), (3, Float32), (3, Float64))
    for count in (0, 1, 2, 255, 256, 257, 513)
        check_cuda_motion(T, count, D)
    end
end

@testset "Resident Float64 gathers preserve the range of weighted fields" begin
    x = dev([0x1p-540])
    field = map(dev, (zeros(4), [0.0, 0x1p-550, 0.0, 0.0], zeros(4)))
    out = ntuple(_ -> dev(zeros(1)), 3)
    status = dev(zeros(Int64, 3))
    CUDA.@cuda fastmath = false threads = 32 K._ch_gather!(
        status,
        out,
        field,
        x,
        4.0,
        1.0,
        4,
        CIC(),
        1,
    )
    @test Array(status) == [3, 1, 2]
    fill!(status, 0)
    CUDA.@cuda fastmath = false threads = 32 K._aoh_gather!(status, out, field, x, 3.0, 1.0, 4, 1)
    @test Array(status) == [3, 1, 2]
    for d = 1:3
        n = ntuple(j -> j == d ? 4 : 2, d)
        dx = ntuple(_ -> 1.0, d)
        data = ntuple(_ -> zeros(n), 3)
        selectdim(data[d], d, 2) .= 0x1p-550
        for pos in (0.0, 0x1p-540, 0x1p-472)
            # The first and third samples are exactly zero and the
            # smallest normal value, respectively. Only the middle fails.
            coords = ntuple(j -> dev([j == d ? pos : 0.0]), d)
            fill!(status, 0)
            CUDA.@cuda fastmath = false threads = 32 K._cx_gather!(
                status,
                out,
                map(dev, data),
                coords,
                dx,
                n,
                CIC(),
                1,
            )
            if pos == 0x1p-540
                @test Array(status) == [3, 1, d]
            else
                @test all(iszero, Array(status))
                @test only(Array(out[d])) == pos * 0x1p-550
            end
        end
    end
end

@testset "Float32 cubic before multiplication by a field or flux" begin
    n = (8, 3, 3)
    dx = ntuple(_ -> 1.0f0, 3)
    w = 2.0f0^100
    field = zeros(Float32, n)
    field[3, :, :] .= w
    f = ntuple(_ -> dev(field), 3)
    out = ntuple(_ -> dev(zeros(Float32, 1)), 3)
    status = dev(zeros(Int64, 3))
    for exponent in (-41, -49, -50, -68)
        a = 2.0f0^exponent
        target = Float64(Rational{BigInt}(a)^3 * Rational{BigInt}(w) / 6)
        x = map(dev, ([a], [0.0f0], [0.0f0]))
        raw = ntuple(_ -> dev(zeros(Float64, n)), 4)
        v = ntuple(_ -> dev([1.0f0]), 3)
        CUDA.@cuda fastmath = false threads = 32 K._cx_deposit!(
            status,
            raw,
            x,
            v,
            dev([w]),
            dx,
            n,
            PCS(),
            1,
        )
        CUDA.@cuda fastmath = false threads = 32 K._cx_gather!(status, out, f, x, dx, n, PCS(), 1)
        @test all(iszero, Array(status))
        for moment in raw
            total = sum(Array(moment)[3, :, :])
            @test total ≈ target rtol = 4eps(Float32)
        end
        for component in out
            @test only(Array(component)) ≈ target rtol = 4eps(Float32)
        end
    end

    # The tensor weight must fit the fixed signed-bin range even if
    # the three individual coefficients fit the wider format.
    x = ntuple(_ -> dev([2.0f0^-50]), 3)
    @test (big(2.0)^(-150) / 6)^3 < big(2.0)^(-450)
    CUDA.@cuda fastmath = false threads = 32 K._cx_gather!(status, out, f, x, dx, n, PCS(), 1)
    @test Array(status) == [3, 1, 0]
end
