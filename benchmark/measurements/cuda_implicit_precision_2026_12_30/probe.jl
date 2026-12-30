module SpectralLightSpeedProbe
using HybridPlasmaPIC, Test
import CUDA
@assert VERSION >= v"1.13"
CUDA.functional() && CUDA.cuFFT.functional() || error("NVIDIA hardware and cuFFT required")
CUDA.allowscalar(false)
const X = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
device(v::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(v)
const c = 0x1.1ba5e353f7ceep+0
const h = 0x1p-40
const A = 0x1p48
const j = 0x1.7c07969ba8815p+48
function marker(q)
    p = ParticleSet{1,Float64}(2; q, m = 1)
    p.x[1] .= (1, 2)
    if q > 0
        p.v[2] .= (1, -1)
    end
    fill!(p.weight, j)
    ParticleSet{1,Float64}(
        map(device, p.x),
        map(device, p.v),
        device(p.weight),
        device(p.id),
        device(p.tag),
        p.q,
        p.m,
    )
end
function setup()
    B = map(device, (zeros(3), zeros(3), [A, 0.0, 0.0]))
    st = init!(
        cuda_implicit_empic(
            (3,),
            (3.0,),
            [marker(1), marker(-1)];
            mobile = (true, false),
            c,
            dt = h,
            B,
            max_iterations = 1,
        ),
    )
    @assert Array(st.fields.B[3]) == [A, 0.0, 0.0]
    st
end
function direct(st)
    X._ces_scope(st) do
        f = st.candidate
        foreach(copyto!, X._cpem_arrays(f), X._cpem_arrays(st.fields))
        for a in (f.J, f.Jraw)
            copyto!(a[2], [0.0, j, -j])
        end
        fill!(st.status, 0)
        X._cpem_certificate!(st, st.fields, f, h, c * c)
    end
end
function check(st, f)
    k = BigFloat(Array(st.g.k[1])[2]) / sqrt(BigFloat(3))
    ey, bz, jy = map(a -> BigFloat.(Array(a)), (f.E[2], f.B[3], f.J[2]))
    b = (bz .+ [A, 0.0, 0.0]) ./ 2
    curl = k .* (circshift(b, 1) .- circshift(b, -1))
    defect(c2) = maximum(abs, ey .- h .* (c2 .* curl .- jy))
    println((;
        E = Float64.(ey),
        B = Float64.(bz),
        J = Float64.(jy),
        tol = 64eps(),
        rounded = Float64(defect(BigFloat(c * c))),
        exact = Float64(defect(BigFloat(c)^2)),
    ))
    defect(BigFloat(c)^2)
end
mode = only(ARGS)
@assert mode in ("before", "after")
st = setup()
before = cuda_implicit_em_host_snapshot(st)
if mode == "before"
    println("certificate ", direct(st))
else
    @test_throws "Maxwell residual" direct(st)
end
@test check(st, st.candidate) > 2 * 64eps()
@test isequal(before, cuda_implicit_em_host_snapshot(st))
ok = try
    step!(st)
    true
catch e
    e isa ArgumentError || rethrow()
    println(e)
    false
end
println("step accepted ", ok, " report ", st.latest)
peak = check(st, ok ? st.fields : st.candidate)
if ok
    mode == "before" || @test peak <= 64eps()
else
    @test isequal(before, cuda_implicit_em_host_snapshot(st))
end
end
