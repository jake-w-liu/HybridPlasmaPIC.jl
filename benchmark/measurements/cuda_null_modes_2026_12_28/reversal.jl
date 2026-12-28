using HybridPlasmaPIC, Test
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("Physical NVIDIA device required")
CUDA.allowscalar(false)
vdev(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
function mirror(v, w, h, M; validate = false)
    c = 2.0^30
    function build()
        p = ParticleSet{1,Float64}(3; q = 1, m = 1)
        p.x[1] .= [0.0, 2.0, 1.0]
        p.v[1] .= [v, -v, 0.0]
        p.weight .= [M, M, w]
        dev = ParticleSet{1,Float64}(
            map(vdev, p.x),
            map(vdev, p.v),
            vdev(p.weight),
            vdev(p.id),
            vdev(p.tag),
            p.q,
            p.m,
        )
        init!(
            cuda_electrostatic_stepper(
                (4,),
                (4.0,),
                dev;
                dt = h,
                shape = CIC(),
                relativistic_c = c,
            ),
        )
    end
    st = build()
    snap = cuda_electrostatic_host_snapshot
    opening = snap(st)
    closing = snap(step!(st))
    work = closing.receipt.kick_work
    exact = setprecision(256) do
        energy(u) = BigFloat(c)^2 * (sqrt(1 + (BigFloat(u) / c)^2) - 1)
        Float64(
            sum(
                BigFloat(a) * (energy(z) - energy(x)) for (a, x, z) in zip(
                    only(closing.species).weight,
                    only(opening.proper)[1],
                    only(closing.proper)[1],
                )
            ),
        )
    end
    println((;
        v,
        w,
        h,
        M,
        Ex = opening.fields.Ex,
        x = only(closing.species).x[1],
        u = only(closing.proper)[1],
        work,
        exact,
        delta = work - exact,
    ))
    flush(stdout)
    if validate
        @test all(isone, only(closing.species).x[1])
        @test iszero(closing.fields.Ex[2])
        @test work ≈ exact rtol = 16eps(Float64)
        mktempdir() do dir
            save_checkpoint(joinpath(dir, "raw"), st)
            archive_run(joinpath(dir, "arc"), st; rng_seed = 0)
            for (resume!, path) in ((load_checkpoint!, "raw"), (load_archive!, "arc"))
                target = build()
                @test isequal(snap(resume!(target, joinpath(dir, path))), closing)
            end
        end
    end
end
function run_reversals(validate)
    for (v, w, h) in (
        (1.125, 5.301437602932778, 2.6666666666666656),
        (1.25, 6.544984694978739, 2.399999999999999),
        (1.5, 9.424777960769383, 1.9999999999999993),
        (1.625, 11.061024134514067, 1.8461538461538456),
        (1.75, 12.828170002158325, 1.714285714285714),
    )
        for M in (1.0, 2.0^52)
            mirror(v, w, h, M; validate)
        end
    end
end

@testset "Reversal work and replay" run_reversals(ARGS != ["observe"])
