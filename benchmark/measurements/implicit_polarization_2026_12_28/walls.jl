using HybridPlasmaPIC, Test
import CUDA
include(joinpath(@__DIR__, "src/test/device/support/cuda_implicit_yee_em.jl"))
# Equal populations of opposite sign follow the same unfolded orbit and
# cancel the entire charge and impulse exactly. Masses still deliver a
# nonzero mechanical impulse at each left or right contact.
function beam(q)
    p = ParticleSet{1,Float64}(1; q, m = 2.0)
    p.x[1][1] = 0.0
    p.v[1][1] = -0.5
    p.weight[1] = 0.25
    resident(p)
end
@testset "Ballistic neutral pair, terminal contact and repeated plate pressure" begin
    for rel in (false, true)
        st = cuda_yee_pec_em_stepper(
            (8,),
            (8.0,),
            [beam(1), beam(-1)];
            dt = 40.0,
            subcycles = 80,
            c = 1.0,
            relativistic = rel,
            implicit = (atol = 1e-13, rtol = 1e-13, max_iterations = 16),
        )
        g = rel ? 2 / sqrt(3) : 1.0
        kinetic = rel ? g - 1 : 0.125
        oldv = -0.5
        # Each particle hits t=0,16,32,48,64,80,96,112. First and
        # second steps each contain three contacts per particle.
        for (j, (x, v, left, right)) in
            enumerate(((4.0, 0.5, 2, 1), (8.0, -0.5, 1, 2), (4.0, -0.5, 1, 1)))
            a = cuda_yee_em_host_snapshot(step!(st))
            r = a.ledger
            @test a.time == 40j
            @test all(p -> only(p.x[1]) == x && only(p.v[1]) == v, a.species)
            @test r.contacts == (2left, 2right)
            @test abs(r.wall_impulse[1] + left * g) < 16eps()
            @test abs(r.wall_impulse[2] - right * g) < 16eps()
            @test abs(g * (v - oldv) + sum(r.wall_impulse)) < 16eps()
            @test abs(r.kinetic - kinetic) < 16eps()
            @test iszero(r.current_work) && iszero(r.wall_work) && iszero(r.field_energy)
            @test iszero(r.gauss_residual) && iszero(r.continuity_residual)
            @test all(c -> all(iszero, c), (a.last_impulse..., a.fields.E..., a.fields.B...))
            println((; rel, a.time, x, v, r.contacts, r.wall_impulse, r.kinetic))
            oldv = v
        end
    end
end
