using Test, HybridPlasmaPIC
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("Physical NVIDIA hardware is required")
CUDA.allowscalar(false)
function resident(p::ParticleSet{D,T}) where {D,T}
    device(a) = CUDA.CuArray{eltype(a),1,CUDA.DeviceMemory}(a)
    ParticleSet{D,T}(
        map(device, p.x),
        map(device, p.v),
        device(p.weight),
        device(p.id),
        device(p.tag),
        p.q,
        p.m,
    )
end
function neutral_lattice(dx, method)
    n = (3, 3, 3)
    T = eltype(dx)
    v = T(prod(Rational{BigInt}, dx))
    p = ParticleSet{3,T}(prod(n); q = 1, m = 1)
    p.weight .= v
    for (i, I) in enumerate(CartesianIndices(n))
        p.id[i] = i
        for d = 1:3
            p.x[d][i] = (I[d] - 1) * dx[d]
        end
    end
    rows = resident(p)
    model = HybridModel(IsothermalElectrons(zero(T)))
    h = T(1 / 16)
    st =
        method == :hybrid ? cuda_hybrid_stepper(n, n .* dx, model, rows; dt = h, shape = CIC()) :
        cuda_electrostatic_stepper(n, n .* dx, rows; dt = h, background_charge = -1, shape = CIC())
    @test st.g.volume === v
    init!(st)
    for i = 0:1
        i > 0 && step!(st)
        state =
            method == :hybrid ? cuda_hybrid_host_snapshot(st) : cuda_electrostatic_host_snapshot(st)
        @test all(a -> all(iszero, a), state.fields.E)
        @test method == :hybrid ? all(isone, state.fields.n) : all(iszero, state.fields.rho)
        @test only(state.species).x == p.x
    end
end
@testset "Extreme normal volumes" begin
    for T in (Float32, Float64), which in (:hybrid, :electrostatic)
        b = T === Float32 ? 75 : 538
        lo, hi = ldexp(one(T), -b), ldexp(one(T), b)
        for spacing in ((hi, hi, lo), (lo, lo, hi), (T(1.5) * lo, lo, hi)),
            dx in (spacing, reverse(spacing))

            @testset "$T $which $dx" begin
                neutral_lattice(dx, which)
            end
        end
    end
end

@testset "Weak-axis Poisson fields" begin
    ext = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
    for d = 1:2, sign in (-1, 1), (major, minor) in ((538, -538), (500, -33), (512, 0))
        kd = sign * ldexp(1.0, minor)
        k = ntuple(j -> CUDA.CuArray([j == d ? kd : ldexp(1.0, major)]), 2)
        # For these spacings the second term of the norm changes the
        # field by less than half an ulp, including at the normal boundary.
        for power in (nothing, 700, 2 * major - minor - 1022, 2 * major - minor - 1023, -30)
            x = isnothing(power) ? 0.0 : ldexp(1.0, power)
            v = complex(x, -x)
            source = CUDA.CuArray(fill(v, 1, 1))
            status = CUDA.zeros(Int64, 3)
            out = similar(source)
            CUDA.@cuda threads = 1 blocks = 1 ext._cex_poisson!(status, out, source, k, d, 1)
            if !isnothing(power) && power + minor - 2 * major < -1022
                @test Array(status) == [8, 1, d]
            else
                @test all(iszero, Array(status))
                value = isnothing(power) ? 0.0 : -sign * ldexp(1.0, power + minor - 2 * major)
                @test only(Array(out)) == complex(value, value)
            end
        end
    end
end
