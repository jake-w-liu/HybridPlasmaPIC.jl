using LinearAlgebra
BLAS.set_num_threads(1)
using Test, HybridPlasmaPIC
import MPI, CUDA
@assert !MPI.Initialized() && CUDA.functional() && CUDA.cuFFT.functional()
@assert realpath(pathof(HybridPlasmaPIC)) == realpath(joinpath(pwd(), "src", "HybridPlasmaPIC.jl"))
CUDA.allowscalar(false)
println((;
    julia = VERSION,
    cuda = pkgversion(CUDA),
    gpu = CUDA.name(CUDA.device()),
    driver = CUDA.driver_version(),
    runtime = CUDA.runtime_version(),
    BLAS = BLAS.get_num_threads(),
    mpi = MPI.Initialized(),
    source = pathof(HybridPlasmaPIC),
))
const K = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
dev(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
dev(p::ParticleSet{D,T}) where {D,T} =
    ParticleSet{D,T}(map(dev, p.x), map(dev, p.v), dev(p.weight), dev(p.id), dev(p.tag), p.q, p.m)
const Q = Rational{BigInt}
function checkrow(T, n::NTuple{D}, x, w, sign = 1) where {D}
    g = FourierGrid(n, T.(n))
    p = ParticleSet{D,T}(1)
    p.x[1][1] = sign * x
    row = dev(p)
    field = zeros(T, n)
    selectdim(field, 1, sign > 0 ? 3 : n[1] - 1) .= w
    f = dev(field)
    z = dev(T[7])
    y = dev(fill(T(7), n))
    target = T(Q(x)^3 * Q(w) / 6)
    sample = try
        gather_scalar!(z, f, row, g, PCS())
        only(Array(z))
    catch e
        sprint(showerror, e)
    end
    spread = try
        deposit_scalar!(y, row, dev(T[w]), g, PCS())
        sum(selectdim(Array(y), 1, sign > 0 ? 3 : n[1] - 1))
    catch e
        sprint(showerror, e)
    end
    println("public ", (; T, n, x, sign, w, coefficient = x^3 / 6, target, sample, spread))
    flush(stdout)
end
function checkes(T, n::NTuple{D}, x, w, charge_sum; implicit = false) where {D}
    p = ParticleSet{D,T}(1)
    q = ParticleSet{D,T}(1; q = -1)
    p.id[1] = 1
    q.id[1] = 2
    p.x[1][1] = x
    p.weight[1] = q.weight[1] = w
    target = T(Q(x)^3 * Q(w) / 6)
    st =
        implicit ?
        cuda_implicit_empic(
            n,
            T.(n),
            [dev(p), dev(q)];
            shape = PCS(),
            dt = T(1 / 8),
            mobile = (false, false),
        ) :
        cuda_electrostatic_stepper(
            n,
            T.(n),
            [dev(p), dev(q)];
            shape = PCS(),
            dt = T(1 / 8),
            charge_sum,
        )
    snap = implicit ? cuda_implicit_em_host_snapshot : cuda_electrostatic_host_snapshot
    result = try
        init!(st)
        h = snap(st)
        mktempdir() do d
            raw = joinpath(d, "raw")
            save_checkpoint(raw, st)
            load_checkpoint!(st, raw)
        end
        (;
            total = sum(selectdim(h.fields.rho, 1, 3)),
            peak = maximum(abs, h.fields.rho),
            replayed = isequal(h, snap(st)),
        )
    catch e
        sprint(showerror, e)
    end
    println("resident ", (; T, n, x, w, charge_sum, implicit, target, result))
    flush(stdout)
end
for (T, x, w, y) in
    ((Float32, 2.0f0^-50, 2.0f0^100, 2.0f0^-49), (Float64, 0x1p-360, 0x1p970, 0x1p-357))
    for n in ((8,), (8, 3), (8, 3, 3)), dx in (x, y), sign in (-1, 1)
        checkrow(T, n, dx, w, sign)
    end
    for n in ((8,), (8, 3, 3)), method in (nothing, :signed_bins), dx in (x, y)
        checkes(T, n, dx, w, method)
    end
    T === Float64 && checkes(T, (7,), x, w, :signed_bins; implicit = true)
end
