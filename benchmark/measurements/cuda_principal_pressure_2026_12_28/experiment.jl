using HybridPlasmaPIC, Test, Serialization, LinearAlgebra
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("Need device")
CUDA.allowscalar(false)
const cu = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
@show VERSION pkgversion(CUDA) CUDA.device() CUDA.name(CUDA.device()) Threads.nthreads() BLAS.get_num_threads()
flush(stdout)
resident(a::Array{T,D}) where {D,T} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
resident(ps::ParticleSet{D,T}) where {D,T} = ParticleSet{D,T}(
    map(resident, ps.x),
    map(resident, ps.v),
    resident(ps.weight),
    resident(ps.id),
    resident(ps.tag),
    ps.q,
    ps.m,
)
function ions(T, n, dx, mass = T(1024))
    D = length(n)
    ps = ParticleSet{D,T}(prod(n); m = mass)
    for (i, I) in enumerate(CartesianIndices(n))
        for d = 1:D
            ps.x[d][i] = (I[d] - 1) * dx[d]
        end
        ps.weight[i] = prod(dx)
    end
    resident(ps)
end
function tensor(T, b, g, k, r, cap)
    R = BigFloat
    b0 = R.(T.(b))
    g0 = R.(T.(g))
    num = sum(b0 .* g0)
    den = sum(abs2, b0)
    flux = @. R(r) * g0 + (R(k) - R(r)) * b0 * num / den
    ref = T.(cap ? flux ./ (1 + sqrt(sum(abs2, flux))) : flux)
    vol(x) = resident(fill(T(x), (3, 3, 3)))
    B = map(vol, b)
    slopes = map(x -> resident(fill(Complex{T}(x), (3, 3, 3))), g)
    p = vol(1)
    status = resident(zeros(Int64, 3))
    if cap
        CUDA.@cuda threads = 32 cu._cx_limited_flux!(
            status,
            slopes,
            B,
            p,
            p,
            Float64(k),
            Float64(r),
            1.0,
            1.0,
            false,
            1.0,
            one(T),
            27,
        )
    else
        CUDA.@cuda threads = 32 cu._cx_tensor_flux!(status, slopes, B, T(k), T(r), one(T), 27)
    end
    out = map(a -> real(first(Array(a))), slopes)
    println((
        T = T,
        b = b,
        g = g,
        k = k,
        r = r,
        cap = cap,
        ref = ref,
        out = out,
        status = Array(status),
    ))
    flush(stdout)
end
function paired(T, k, r, v; coupled = false)
    n = (5, 5, 4)
    dx = (one(T), one(T), ldexp(one(T), 60))
    B = ntuple(d -> [T(d == 3 || z == 0) for x = -2:2, y = -2:2, z = 0:3], 3)
    p = T[16 + x + v * y + x * sinpi(z / 2) for x = -2:2, y = -2:2, z = 0:3]
    law = FieldAlignedConductingElectrons{T}(2; κ_parallel = k, κ_perpendicular = r)
    st = init!(
        cuda_hybrid_stepper(
            n,
            n .* dx,
            HybridModel(law),
            ions(T, n, dx);
            dt = T(1 / 64),
            shape = NGP(),
            B = map(resident, B),
            pe = resident(p),
            heat_operator = :paired_faces,
        ),
    )
    ref = (T(k) - T(r)) / 3 / dx[3]
    rate = cu._ch_scope(st) do
        a = st.work.adiabatic.rates[1]
        cu._cx_heat!(st, a, st.fields.pe, st.fields.n, st.fields.B)
        Array(a)
    end
    println((
        T = T,
        k = k,
        r = r,
        ref = ref,
        actual = rate[3, 3, 1],
        mass = sum(Float64, rate),
        loss = -sum(Float64, p .* rate),
        policy = cu._cx_policy(st),
    ))
    flush(stdout)
    if coupled
        step!(st)
        saved = cuda_hybrid_host_snapshot(st)
        @show minimum(saved.fields.pe) saved.policy
    end
end
for T in (Float32, Float64), cap in (false, true)
    tiny = T(2)^(-60)
    for (k, r, g) in
        ((3, 1, (1, -2.5, tiny)), (1, 2, (1, 5, tiny)), (T(2)^55, 1, (1, -1, -T(3) / T(2)^55)))
        tensor(T, (1, 1, 1), g, k, r, cap)
    end
end
for T in (Float32, Float64)
    paired(T, 3, 1, -2.5)
    paired(T, 1, 2, 5)
end
