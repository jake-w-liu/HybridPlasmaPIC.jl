# An independent real-space comparison on a three-cell torus. PCS
# reaches a repeated node on every axis. Sum every periodic image.
using HybridPlasmaPIC, LinearAlgebra, Test, Main.TestSupport

function spline(shape, r)
    x = abs(r)
    if shape isa TSC
        return x <= 0.5 ? 3 / 4 - x^2 : max(0, 1.5 - x)^2 / 2
    end
    return x <= 1 ? (4 - 6x^2 + 3x^3) / 6 : max(0, 2 - x)^3 / 6
end

function profile(shape, x)
    return map(CartesianIndices(ntuple(_ -> 3, length(x)))) do I
        prod(eachindex(x)) do d
            sum(k -> spline(shape, Float64(x[d]) - (I[d] - 1) + 3k), -1:1)
        end
    end
end

function cloud(::Val{D}, T, shape; component = true, reduced = true) where {D}
    grid = FourierGrid(ntuple(_ -> 3, D), ntuple(_ -> T(3), D))
    ps = [ParticleSet{D,T}(1; q, m = 1) for q in (-1, 1)]
    for row in ps
        row.weight[1] = T(1 / 4)
        for d = 1:D
            row.x[d][1] = T((1 / 32, 1.5, 2.75)[d])
        end
    end
    for d = 1:3
        ps[1].v[d][1] = T((-1.25, 0.25, 0.125)[d])
    end
    st = ImplicitEMPICStepper(
        grid,
        shape,
        ps;
        c = 2,
        mobile = [true, false],
        nonlinear_rtol = 0,
        nonlinear_atol = max(T(1e-11), 128eps(T)),
        component_forcing = component,
        reduce_turns = reduced,
    )
    for I in CartesianIndices(grid.n)
        st.fields.E[2][I] = T((1 / 4, -1 / 8, 0)[I[1]])
        st.fields.B[3][I] = T((1 / 8, -1 / 4, 1 / 16)[I[1]])
    end
    init!(st, ps)
    return st, ps
end

function check_cloud(dims, T, shape)
    st, ps = cloud(dims, T, shape)
    h = T(1 / 8)
    E = map(copy, st.fields.E)
    B = map(copy, st.fields.B)
    x = map(only, first(ps).x)
    v = collect(map(only, first(ps).v))
    step!(st, ps, h)
    r = st.last_report
    u = collect(map(only, first(ps).v))
    mean = (u + v) / 2
    xmid = ntuple(i -> mod(Float64(x[i]) + Float64(mean[i]) * h / 2, 3), length(x))
    xend = map(only, first(ps).x)
    @test first(xend) > 2
    @test x == map(only, last(ps).x)
    @test all(iszero, map(only, last(ps).v))
    for i in eachindex(x)
        @test xend[i] == T(mod(Float64(x[i]) + Float64(mean[i]) * h, 3))
    end
    a, b, z = map(y -> profile(shape, y), (x, xmid, xend))
    @test maximum(y -> abs(sum(y) - 1), (a, b, z)) <= 16eps()
    @test all(iszero, st.fields.rho_n)
    @test maximum(abs, st.fields.rho_np1 .- (a .- z) ./ 4) <= 8eps(T)
    for d = 1:3
        @test maximum(abs, st.fields.Jraw[d] .+ mean[d] .* b ./ 4) <= 8eps(T)
    end
    average(old, now) = [sum(b .* (Float64.(old[i]) .+ now[i])) / 2 for i = 1:3]
    e = average(E, st.fields.E)
    mag = average(B, st.fields.B)
    # Eliminate the Boris rotation via its centered Lorentz equation.
    @test maximum(abs, (Float64.(u) .- v) .+ h .* (e .+ cross(mean, mag))) <= 4r.tolerance
    energy = -h * dot(mean, e) / 4
    @test abs(Float64(r.raw_work) - energy) <= 8eps(T)
    @test abs(Float64(r.particle_work) - energy) <= 8eps(T)
    @test max(r.velocity_residual, r.electric_residual, r.magnetic_residual) <= r.tolerance
    @test max(r.gauss, r.continuity, r.magnetic_divergence) <= 256eps(T)
    @test r.delta_kinetic + r.delta_field == r.energy_change == sum(r.defects)
end

@testset "Higher-order periodic implicit shapes" begin
    for T in (Float32, Float64), shape in (TSC(), PCS())
        @testset "$shape in $T" begin
            for d = 1:3
                check_cloud(Val(d), T, shape)
            end
            make() = cloud(Val(1), T, shape)
            refused = [
                "family/schema/phase" => (s -> merge(s, (; schema = s.schema - 8))),
                "fixed configuration" => (
                    s -> merge(s, (; configuration = merge(s.configuration, (; shape = :cic))))
                ),
            ]
            check_restart(make, (m, s) -> step!(m, s, T(1 / 8)); refused)
        end
    end
    for (i, shape) in enumerate((CIC(), TSC(), PCS())),
        reduced in (false, true),
        component in (false, true)

        st, ps = cloud(Val(1), Float64, shape; component, reduced)
        r = HybridPlasmaPIC._checkpoint_state(st, ps)
        @test r.schema == 2 + 2reduced + 4component + 8(i - 1)
        @test r.configuration.shape === (:cic, :tsc, :pcs)[i]
    end
end

@testset "A uniform one-quantum electric field accelerates a tracer in $T" for T in
                                                                               (Float32, Float64)
    for shape in (CIC(), TSC(), PCS())
        tiny = nextfloat(zero(T))
        p = ParticleSet{3,T}(1; q = 1, m = tiny)
        p.weight[1] = 0
        g = FourierGrid((3, 3, 3), (T(3), T(3), T(3)))
        st = ImplicitEMPICStepper(
            g,
            shape,
            [p];
            c = 1,
            nonlinear_atol = 16eps(T),
            nonlinear_rtol = 0,
        )
        fill!(st.fields.E[1], tiny)
        init!(st, [p])
        h = T(1 / 4)
        step!(st, [p], h)
        @test all(==(tiny), st.fields.E[1])
        @test only(st.work.Ep[1]) == tiny
        @test abs(only(p.v[1]) - h) <= 16eps(T)
        @test abs(only(p.x[1]) - h^2 / 2) <= 16eps(T)
        @test st.last_report.initial_residual == h
    end
end
