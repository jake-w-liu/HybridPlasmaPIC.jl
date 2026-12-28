using HybridPlasmaPIC, Test, Random
import CUDA
const H = HybridPlasmaPIC
const K = Base.get_extension(H, :HybridPlasmaPICCUDAExt)
@assert VERSION == v"1.13.5"
@assert CUDA.functional()
CUDA.allowscalar(false)
println("Julia ", VERSION, " CUDA ", pkgversion(CUDA), " GPU ", CUDA.name(CUDA.device()))
flush(stdout)
dev(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
function crossing(shape, lo, hi, x, velocity)
    n = length(x)
    field = dev(zeros(hi - lo + 1))
    out, vx, masks = dev(zeros(n)), dev(zeros(n)), ntuple(_ -> dev(zeros(Int32, n)), 3)
    model = (; stream = CUDA.stream(), status = dev(zeros(Int64, 3)))
    K._ch_launch!(
        model,
        "neighbor wrap",
        K._dcp_drift!,
        n,
        out,
        vx,
        masks,
        dev(x),
        dev(velocity),
        field,
        0.0,
        1.0,
        1.0,
        1 / 16,
        16,
        lo,
        hi,
        shape,
        (0.0, 0.0),
    )
    Q = Rational{BigInt}
    goal = map(x, velocity) do a, b
        z = Float64(mod(Q(a) + Q(b), Q(1)))
        z >= 1 ? 0.0 : z
    end
    position = Array(out)
    wrong = count(i -> position[i] != goal[i], 1:n)
    missed = count(i -> floor(Int, 16position[i]) != floor(Int, 16goal[i]), 1:n)
    @assert iszero(wrong) && iszero(missed)
    println((;
        shape,
        lo,
        n,
        wrong,
        missed,
        first = (x[1], velocity[1]),
        got = position[1],
        expected = goal[1],
        mask = map(a -> first(Array(a)), masks),
    ))
end
for shape in (CIC(), TSC())
    x = Float64[3*0x1p-108]
    v = Float64[-nextfloat(0x1p-54)]
    for j = 1:399, k = -1:3
        push!(x, ldexp(Float64(j), -115))
        push!(v, -nextfloat(0x1p-54, k))
    end
    crossing(shape, 1, 8, x, v)
    crossing(shape, 9, 16, [prevfloat(1.0), prevfloat(1.0)], [3 * 0x1p-54, 0.01])
end
println("Primitive check complete")
flush(stdout)
