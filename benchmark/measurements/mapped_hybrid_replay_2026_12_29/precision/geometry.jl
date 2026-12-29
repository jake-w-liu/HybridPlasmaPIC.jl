using Test, LinearAlgebra, Serialization
@testset "Independent annulus inverse, signs and contact budget" begin
    for T in (Float32, Float64), delta in T.((-1 / 4, 0, 1 / 4))
        m = ToroidalAnnulusGrid(
            (3, 3, 3);
            R0 = 3,
            r_inner = 1 / 2,
            r_outer = 1,
            elongation = 1.5,
            Z0 = 0.5,
            radial_shift = -delta,
            vertical_shift = 0.25,
            triangularity = delta,
            T,
        )
        # On the top vertical line R = 3, z = 1/2 + 7r/4. The unit normal is z.
        x = T.((3, 0, 29 / 16))
        v = T.((0, 0, 7 / 8))
        point = T.((1 / 4, 1 / 4, 0))
        @test to_cartesian(m, point) == x
        @test to_logical(m, x) == point
        phase = toroidal_annulus_material_phase(m, point; coordinates = :logical)
        @test phase.logical == point && phase.wall === :interior
        @test all(
            w -> sum(w.weights) == 1 && all(>=(0), w.weights),
            toroidal_annulus_material_stencil(m, phase),
        )
        @test toroidal_annulus_contact(m, x, v, prevfloat(T(0.5))) === nothing
        contact = toroidal_annulus_contact(m, x, v, T(0.5))
        @test contact.time == (T(0.5), T(0.5)) && contact.face == 2
        @test_throws "budget" toroidal_annulus_specular_drift(
            m,
            phase,
            v,
            T(2);
            max_wall_contacts = 1,
        )
        out = toroidal_annulus_specular_drift(m, phase, v, T(2); max_wall_contacts = 2)
        @test out.phase.position == phase.position && out.velocity == v
        @test getfield.(out.events, :face) == [2, 1]
        @test getfield.(out.events, :time) == [1 // 2, 3 // 2]
        @test iszero(out.specific_velocity_rounding_work)
    end
    for T in (Float32, Float64)
        major = ldexp(one(T), precision(T))
        m = ToroidalAnnulusGrid((3, 3, 3); R0 = major, r_inner = 0.5, r_outer = 1, T)
        x = (major, sqrt(major), T(0.25))
        radial = hypot(big(x[1]), big(x[2])) - big(major)
        expected = T(hypot(radial, big(x[3])) - big(0.5))
        @test first(to_logical(m, x)) == expected
        bad = (major, prevfloat(sqrt(major)), zero(T))
        @test hypot(big(bad[1]), big(bad[2])) - big(major) < 0.5
        @test_throws ArgumentError to_logical(m, bad)
    end
end
function tg_model(T)
    m = ToroidalGrid(4, 1, 4, 6, 5; T)
    p = ParticleSet{3,T}(3; q = T(0.5), m = T(2))
    for i = 1:3
        point = to_cartesian(m, T((i - 1) / 4), T(-i / 5), T(i / 7))
        velocity = T.((i / 16, -i / 32, 1 / 16))
        p.weight[i] = T(i / 4)
        for d = 1:3
            p.x[d][i], p.v[d][i] = point[d], velocity[d]
        end
    end
    return ToroidalHybridPIC(m, p; toroidal_field = 0.25, background_charge_density = 1)
end
@testset "Independent solid torus work and persistence" begin
    for T in (Float32, Float64)
        st = tg_model(T)
        g = st.mesh
        s = toroidal_hybrid_snapshot(st)
        m = toroidal_metrics(g)
        d = toroidal_hybrid_diagnostics(st)
        volume = sum(m.volume) * length(g.φ)
        @test volume ≈ 2pi^2 * 4 rtol = 32eps(T)
        @test d.total_ion_charge ≈ 3 / 4 rtol = 32eps(T)
        @test sum(m.volume .* s.density) ≈ 3 / 4 rtol = 32eps(T)
        for i in eachindex(s.magnetic)
            field =
                cross(collect(s.current[i] .- s.ion_current[i]), collect(s.magnetic[i])) /
                (s.density[i] + 1)
            @test collect(s.electric[i]) ≈ field atol = 8eps(T)
            @test abs(dot(s.current[i] .- s.ion_current[i], s.electric[i])) <= 32eps(T)
        end
        @test abs(d.ion_power) <= 64eps(T)
        step!(st, T(1 / 128))
        @test toroidal_hybrid_diagnostics(st).max_divergence <= 64eps(T)
        raw = joinpath(pwd(), "grid-$T.raw")
        save_checkpoint(raw, st)
        archive_run(raw * ".archive", st; rng_seed = 0)
        @test deserialize(raw).schema == 4
        @test isequal(deserialize(raw), load_run(raw * ".archive").state)
        step!(st, T(1 / 256))
        save_checkpoint(raw * ".continued", st)
    end
end
