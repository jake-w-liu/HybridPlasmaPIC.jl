module CUDAYeeGeometry

using HybridPlasmaPIC, Test
using Serialization: serialize
import CUDA

CUDA.functional() && CUDA.cuFFT.functional() ||
    error("The periodic Yee geometry tests require an NVIDIA GPU and cuFFT")
CUDA.allowscalar(false)

const snap = cuda_yee_em_host_snapshot
device(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
function marker(x, vx, vy; q = 1, weight = 1)
    p = ParticleSet{1,Float64}(1; q, m = 1)
    only(p.x)[1], p.v[1][1], p.v[2][1], p.weight[1] = x, vx, vy, weight
    return ParticleSet{1,Float64}(
        map(device, p.x),
        map(device, p.v),
        device(p.weight),
        device(p.id),
        device(p.tag),
        p.q,
        p.m,
    )
end

@testset "CIC fields on opposite sides of a rounded plane" begin
    Q = Rational{BigInt}
    lo, hi = prevfloat(0.9), 0.9
    @test Q(lo) < 3Q(0.3) < Q(hi)
    @test lo / 0.3 == hi / 0.3 == 3
    h = 1 / 16
    for (proof, rel) in ((:batch, false), (:particle, false), (:batch, true))
        for (x, dx) in ((lo, 0.3), (hi, 0.3), (0.75, 0.25))
            face = floor(Int, Q(x) / Q(dx)) + 1
            vy = rel ? 0.0 : 0.3
            p = marker(x, 0, vy)
            st = init!(
                cuda_yee_em_stepper(
                    (4,),
                    (4dx,),
                    p;
                    dt = h,
                    boris_certificate = proof,
                    relativistic = rel,
                ),
            )
            seed = snap(st)
            @test seed.fields.rho == [0.0, 0.0, 0.0, 1 / dx]
            drift = h / 2 * seed.fields.E[1][face]
            rel && (drift /= hypot(1, drift))
            expected = snap(step!(st))
            @test only(expected.species[1].x[1]) ≈ x + h * drift atol = eps() rtol = 0
            @test sign(only(expected.species[1].x[1]) - x) == (x == lo ? -1 : 1)
            mktempdir() do dir
                path = joinpath(dir, "orbit")
                save_checkpoint(path, st)
                @test isequal(snap(load_checkpoint!(st, path)), expected)
            end
        end
    end

    # A transverse magnetic jump and a weightless marker isolate the
    # face used by the first rotation. The nodal electric field is zero.
    B = (zeros(4), zeros(4), [0.0, 0.0, -0.25, 0.25])
    for (x, face) in ((lo, 3), (hi, 4))
        p = marker(x, 0, 0.3; weight = 0)
        st = init!(cuda_yee_em_stepper((4,), (1.2,), p; dt = h, B = map(device, B)))
        t = h / 4 * B[3][face]
        expected = x + h * 0.3 * (2t / (1 + t^2))
        @test only(snap(step!(st)).species[1].x[1]) ≈ expected atol = eps() rtol = 0
    end
end

@testset "Neutral PCS opening and fine positions on replay" for rel in (false, true)
    function orbit(x, v)
        p = marker(x, v, 0; q = 0)
        return cuda_yee_em_stepper(
            (8,),
            (0x1p33,),
            p;
            dt = 1 / 8,
            subcycles = 2,
            shape = PCS(),
            relativistic = rel,
            boris_certificate = rel ? :batch : :particle,
        )
    end
    # The cell width is 2^30. The closing chart resolves for both
    # flights but one intermediate or opening fraction is subnormal.
    @test_throws "PCS chart" step!(init!(orbit(0.0, 0x1p-989)))
    @test_throws "PCS chart" init!(orbit(0x1p-993, 0x1p-988))
    st = step!(init!(orbit(0.0, 0.0)))
    before = snap(st)
    target = step!(init!(orbit(0.0, 0x1p-988)))
    accepted = snap(target)
    mktempdir() do dir
        raw, arc = joinpath(dir, "raw"), joinpath(dir, "archive")
        for (x, v) in ((0.0, 0x1p-989), (0x1p-993, 0x1p-988))
            save_checkpoint(raw, st)
            archive_run(arc, st; rng_seed = 7)
            original = read(raw), read(arc)
            fields = (
                only(st.opening_position.accepted),
                only(st.previous_velocity)[1],
                only(st.species).x[1],
                only(st.species).v[1],
            )
            foreach(fill!, fields, (x, v, x + v / 8, v))
            bad = snap(st)
            @test_throws "PCS chart" save_checkpoint(raw, st)
            @test_throws "PCS chart" archive_run(arc, st; rng_seed = 7)
            @test (read(raw), read(arc)) == original
            foreach(a -> fill!(a, 0.0), fields)
            @test isequal(snap(st), before)
            serialize(raw, bad)
            save_run(arc, bad, load_run(arc).meta)
            for (load!, path) in ((load_checkpoint!, raw), (load_archive!, arc))
                @test_throws "PCS chart" load!(target, path)
                @test isequal(snap(target), accepted)
            end
        end
        save_checkpoint(raw, target)
        @test isequal(snap(load_checkpoint!(st, raw)), accepted)
        @test isequal(snap(step!(st)), snap(step!(target)))
    end
end

end
