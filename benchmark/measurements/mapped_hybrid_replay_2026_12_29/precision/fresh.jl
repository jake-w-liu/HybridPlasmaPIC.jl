using HybridPlasmaPIC, Serialization, Test, LinearAlgebra
BLAS.set_num_threads(1)
const H = HybridPlasmaPIC
println(
    "Fresh process ",
    VERSION,
    " Julia threads ",
    Threads.nthreads(),
    " BLAS ",
    BLAS.get_num_threads(),
)
function fresh_shear(T, tracer)
    g = PeriodicShearGrid(FourierGrid((3, 3, 3), T.((1, 3, 2))); amplitude = 1 / 4)
    species = [ParticleSet{3,T}(27)]
    load_sheared_uniform!(only(species), g; number_density = 1)
    if tracer
        push!(species, ParticleSet{3,T}(1))
        species[2].weight[1] = 0
    end
    return ShearedPeriodicHybridPIC(g, species; Te = 0, B0 = (0, 0, 0))
end
function fresh_annulus(T)
    m = ToroidalAnnulusGrid((3, 3, 3); R0 = 3, r_inner = 1 / 2, r_outer = 1, T)
    p = ParticleSet{3,T}(18)
    load_toroidal_annulus_cold!(p, m; number_density = 1)
    return ToroidalAnnulusHybridPIC(
        m,
        [p];
        particle_boundary = :specular,
        beta0 = ntuple(_ -> zeros(T, m.n), 3),
    )
end
function fresh_grid(T)
    m = ToroidalGrid(4, 1, 4, 6, 5; T)
    p = ParticleSet{3,T}(3; q = 0.5, m = 2)
    p.weight .= T.((1 / 4, 1 / 2, 3 / 4))
    p.x[1] .= 4
    return ToroidalHybridPIC(m, p; toroidal_field = 0.25, background_charge_density = 1)
end
@testset "Fresh process restore and continuation" begin
    for T in (Float32, Float64), archived in (true, false)
        readstate! = archived ? load_archive! : load_checkpoint!
        ext = archived ? ".archive" : ""
        for tracer in (true, false)
            f = joinpath(pwd(), "wind-$T-$tracer.raw")
            st = fresh_shear(T, tracer)
            readstate!(st, f * ext)
            saved = deserialize(f)
            @test isequal(H._checkpoint_state(st, st.owners), saved)
            step!(st, st.owners, one(T))
            after = H._checkpoint_state(st, st.owners)
            @test st.time == 2 && st.step == 2
            @test isequal(after.species, saved.species) && isequal(after.fields, saved.fields)
        end
        f = joinpath(pwd(), "clock-$T.raw")
        w = fresh_annulus(T)
        readstate!(w, f * ext)
        saved = deserialize(f)
        @test isequal(H._checkpoint_state(w), saved)
        @test_throws "cannot advance" readstate!(w, f * ext * ".damaged")
        @test isequal(H._checkpoint_state(w), saved)
        step!(w, w.owners, T(1 / 8))
        @test w.step == saved.step + 1 && w.time == saved.time + T(1 / 8)
        @test isequal(w.material.history, saved.material_history)
        f = joinpath(pwd(), "grid-$T.raw")
        grid = fresh_grid(T)
        readstate!(grid, f * ext)
        step!(grid, T(1 / 256))
        expected = deserialize(f * ".continued")
        @test isequal(grid.state, expected.state)
        @test grid.step == expected.step && grid.time == expected.time
    end
end
@testset "Arbitrary unequal RK4 rates and clock widths" begin
    for T in (Float32, Float64), L in T.((0.25, 0.75, 1, 3.5)), code in (1, 2, 6)
        mesh = PeriodicShearGrid(FourierGrid((3, 3, 3), T.((L, 3, 3))); amplitude = 0.25)
        p = ParticleSet{3,T}(27)
        load_sheared_uniform!(p, mesh; number_density = 1)
        st = init!(ShearedPeriodicHybridPIC(mesh, [p]; Te = 0, B0 = (0, 0, 0)))
        w = st.work
        H._sh_copy!(w.old, st.owners, st.beta)
        rates = code == 6 ? w.rates : (w.rates[1],)
        coeff = code == 6 ? (1, 2, 2, 1) : (1,)
        for (i, r) in enumerate(rates)
            r.particles[1].x[1] .= T((-1)^i) * ldexp(T(1.125), precision(T) + i)
        end
        for h in (T(0.375), T(1.25))
            H._sh_affine!(w.endpoint, w.old, rates, H._RK4Affine(h, code), st.g.L)
            for i in eachindex(p.weight)
                u = sum(
                    a * Rational{BigInt}(r.particles[1].x[1][i]) for (a, r) in zip(coeff, rates)
                )
                exact = mod(
                    Rational{BigInt}(p.x[1][i]) + Rational{BigInt}(h) * u / code,
                    Rational{BigInt}(L),
                )
                expected = T(exact)
                @test w.endpoint.species[1].x[1][i] == (expected == L ? 0 : expected)
            end
        end
    end
end
include(joinpath(pkgdir(HybridPlasmaPIC), "benchmark", "sheared_hall_wave.jl"))
