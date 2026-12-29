module YEEChargeAndWork

using HybridPlasmaPIC, Test
import CUDA

CUDA.functional() && CUDA.cuFFT.functional() || error("An NVIDIA GPU and cuFFT are required")
CUDA.allowscalar(false)

const Q = Rational{BigInt}
device(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)

function population(k, q, L)
    p = ParticleSet{1,Float32}(k; q, m = 2)
    for i = 1:k
        p.x[1][i] = mod((i * 0.38196601125 + (q > 0 ? 0.0 : 0.125)) * L, L)
        p.v[1][i] = 0.125 * sin(i)
        p.v[2][i] = 0.125 + 0.03125 * cos(i)
        p.v[3][i] = 0.25 * cos(2i)
        p.weight[i] = (8 + mod(i, 5)) / 256
    end
    return ParticleSet{1,Float32}(
        map(device, p.x),
        map(device, p.v),
        device(p.weight),
        device(p.id),
        device(p.tag),
        p.q,
        p.m,
    )
end

@testset "Float32 signed populations, near block boundaries" begin
    for n in (17, 33), shape in (CIC(), TSC(), PCS())
        L = n * 1.2f0 + 0.0625f0
        populations = [population(255, -1, L), population(256, 1, L), population(257, 0, L)]
        st = init!(
            cuda_yee_em_stepper(
                (n,),
                (L,),
                populations;
                dt = 0.0625f0,
                c = 1.25f0,
                shape,
                boris_certificate = :particle,
                subcycles = 2,
                current_correction = :longitudinal,
            ),
        )
        Qdx = Q(only(st.g.dx))
        energy(f) = Qdx / 2 * sum(Q(f.E[d][i])^2 + Q(st.c)^2 * Q(f.B[d][i])^2 for i = 1:n, d = 1:3)
        kinetic(r, v) =
            Q(r.m) / 2 * sum(Q(r.weight[i]) * Q(v[d][i])^2 for i in eachindex(r.weight), d = 1:3)
        for k = 1:3
            step!(st)
            s, r = cuda_yee_em_host_snapshot(st), cuda_yee_em_host_diagnostics(st)
            @test energy(s.fields) == r.field_energy
            @test r.last_field_change == energy(s.fields) - energy(s.previous)
            @test sum(kinetic(ps, ps.v) for ps in s.species) == r.kinetic_energy
            @test r.last_kinetic_change ==
                  r.kinetic_energy -
                  sum(kinetic(ps, v) for (ps, v) in zip(s.species, s.previous_velocity))
            @test r.last_charge_continuity_error < eps(Float32)
            @test r.last_max_fine_continuity_error < eps(Float32)
            @test r.projected_gauss_error < eps(Float32)
        end
        mktempdir() do dir
            path = joinpath(dir, "save")
            save_checkpoint(path, st)
            expected = cuda_yee_em_host_snapshot(st)
            step!(st)
            load_checkpoint!(st, path)
            @test isequal(cuda_yee_em_host_snapshot(st), expected)
        end
    end
end

end
