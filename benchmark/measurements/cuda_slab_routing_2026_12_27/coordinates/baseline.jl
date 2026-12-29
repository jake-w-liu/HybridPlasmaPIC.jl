include("base.jl")
const K = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
dev(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
function launch!(f, args...)
    status = dev(zeros(Int64, 3))
    CUDA.@cuda fastmath = false threads = 32 blocks = 1 f(status, args...)
    Array(status)
end
let x = 0x1.0p-1000, dx = 0x1.0p100, w = 0x1.0p970
    n = 8
    L = dx * n
    geo = (L, dx, n, 1, 4, CIC())
    rho = dev(zeros(5))
    @show launch!(K._dcp_owned!, dev([x]), geo..., nothing, 1)
    @show launch!(K._dcp_charge!, rho, dev([0.0]), dev([w]), -1.0, geo..., 1)
    @show launch!(K._dcp_charge!, rho, dev([x]), dev([w]), 1.0, geo..., 1)
    Q = Rational{BigInt}
    @show x dx w (x / dx) Float64(Q(w) * Q(x) / Q(dx)^2) Array(rho)
    @show K._dcp_restart_cell(x, (; L = (L,), n = (n,), dx = (dx,)))
    p = dev([0.0])
    vx = dev([0.0])
    m = ntuple(i -> dev(zeros(Int32, 1)), 3)
    @show launch!(
        K._dcp_drift!,
        p,
        vx,
        m,
        dev([0.0]),
        dev([x]),
        dev(zeros(4)),
        0.0,
        1.0,
        geo...,
        (0.0, 0.0),
        1,
    )
    wind = (dev(zeros(1)), dev(zeros(1)))
    @show launch!(
        K._dcp_general_drift!,
        p,
        vx,
        m,
        dev(zeros(Int32, 1)),
        wind,
        dev([0.0]),
        dev([x]),
        dev([w]),
        dev(zeros(4)),
        1.0,
        0.0,
        1.0,
        L,
        dx,
        n,
        dev([4, 8]),
        0,
        1,
        4,
        CIC(),
        (0.0, 0.0),
        1,
    )
    @show Array(p) Array(wind[2]) Float64(Q(w) * Q(x) / Q(L))
end
finish()
