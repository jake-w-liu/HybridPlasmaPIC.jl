include("common.jl")
using Serialization
const snap = cuda_yee_em_host_snapshot
@testset "PEC cell-coordinate loss at the end of a flight" begin
    for rel in (true, false),
        implicit in (nothing, (atol = 1e-13, rtol = 1e-13, max_iterations = 16))

        p = pop(Float64; q = 0, n = 1, x = 0.0, vx = 0x1p-200)
        st = cuda_yee_pec_em_stepper(
            (8,),
            (0x1p103,),
            p;
            dt = 0x1p-800,
            relativistic = rel,
            implicit,
        )
        snap0 = snap(st)
        for attempt = 1:2
            @test_throws ArgumentError step!(st)
            @test isequal(snap(st), snap0)
        end
    end
end
@testset "PEC range replay on raw and archive" begin
    x = 0x1p-1000
    p = pop(Float64; q = 1, n = 1, x = 0.0, weight = 0x1p970)
    st = cuda_yee_pec_em_stepper((8,), (0x1p103,), p; dt = 1 / 8)
    saved = snap(st)
    mktempdir() do dir
        raw, arc = joinpath(dir, "raw"), joinpath(dir, "archive")
        save_checkpoint(raw, st)
        archive_run(arc, st; rng_seed = 0)
        old = read(raw), read(arc)
        for a in (only(p.x), first(only(st.previous_motion)))
            fill!(a, x)
        end
        @test_throws "opening particles" save_checkpoint(raw, st)
        @test_throws "opening particles" archive_run(arc, st; rng_seed = 0)
        @test old == (read(raw), read(arc))
        for a in (only(p.x), first(only(st.previous_motion)))
            fill!(a, 0.0)
        end
        bad = deepcopy(saved)
        only(bad.species).x[1][1] = x
        only(bad.previous_motion).x[1] = x
        serialize(raw, bad)
        save_run(arc, bad, load_run(arc).meta)
        for (load!, path) in ((load_checkpoint!, raw), (load_archive!, arc))
            @test_throws "opening particles" load!(st, path)
            @test isequal(snap(st), saved)
        end
    end
end
@testset "Discontinuous face next to the periodic seam" begin
    x = prevfloat(0.9)
    h = 1 / 16
    for (proof, rel) in ((:particle, false), (:batch, false), (:batch, true))
        p = pop(Float64; q = 1, n = 1, x = x, vy = rel ? 0.0 : 0.3)
        st = init!(
            cuda_yee_em_stepper(
                (3,),
                (0.9,),
                p;
                dt = h,
                relativistic = rel,
                boris_certificate = proof,
            ),
        )
        f = Array(st.fields.E[1])
        v = h * f[3] / 2
        rel && (v /= hypot(1, v))
        @test x / only(st.g.dx) == 3
        @test f[1] > 0 > f[3]
        y = only(snap(step!(st)).species[1].x[1])
        @test y < x
        @test y ≈ x + h * v atol = eps() rtol = 0
    end
end
