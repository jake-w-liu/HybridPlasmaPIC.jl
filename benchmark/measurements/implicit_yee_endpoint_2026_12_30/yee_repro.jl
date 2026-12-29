using HybridPlasmaPIC, Test
@assert VERSION >= v"1.13"
@assert realpath(pathof(HybridPlasmaPIC)) == realpath("src/HybridPlasmaPIC.jl")
@show VERSION pathof(HybridPlasmaPIC)

function build(
    ::Type{T},
    direction,
    scale;
    subcycles = 1,
    rtol = zero(T),
    preconditioner = :identity,
) where {T}
    grid = YeeGrid((4,), (T(4),); boundaries = (:periodic,))
    species = [ParticleSet{1,T}(1; q, m = 1) for q in (1, -1, 1)]
    for (ps, v, w) in zip(species, (3 / 4, 3 / 8, 0), (1, 2, 1))
        ps.x[1][1] = 1.5
        ps.v[1][1] = direction * v
        ps.weight[1] = w * scale
    end
    st = ImplicitYeeEMPICStepper(
        grid,
        species;
        shape = YeeTriangularCloud(T(1 / 4)),
        nonlinear_rtol = rtol,
        subcycles,
        preconditioner,
    )
    init!(st, species)
    return st, species
end

fixed = only(ARGS) == "after"
@assert fixed || only(ARGS) == "before"
@testset "Stored endpoint and solver residuals" begin
    for T in (Float32, Float64),
        direction in (-1, 1),
        rtol in (zero(T), sqrt(eps(T))),
        preconditioner in (:identity, :vacuum_maxwell),
        scale in (T(64), T(128), inv(eps(T)))

        h = eps(T)
        st, rows = build(T, direction, scale; rtol, preconditioner)
        step!(st, rows, h / 2)
        prior = st.last_report
        @test prior.energy_change == 0
        if fixed && scale > 64
            @test_throws ["endpoint_domain", "exact_final_residual"] step!(st, rows, h)
            @test st.step[] == 1 && st.time[] == h / 2 && st.last_report === prior
            @test all(iszero, st.fields.E[1]) && !st.busy[]
            @test all(ps -> ps.x[1][1] == T(1.5), rows)
            @test step!(st, rows, h / 2) === st
            @test st.step[] == 2 && st.time[] == h
        else
            step!(st, rows, h)
            report = st.last_report
            physical = maximum(abs, st.fields.E[1] .+ h .* st.J[1])
            @test report.newton_iterations == 0
            @test all(iszero, st.J[1]) && report.gauss == 0
            @test physical == 3 * h * scale / 4
            @test report.exact_residuals[2] == (fixed ? physical : 0)
            @test report.delta_field == 3 * (h * scale)^2 / 8
            @test (physical > report.tolerance) == (scale > 64)
            @test implicit_yee_em_diagnostics(st).last_report.energy_change == report.delta_field
            println((;
                T,
                direction,
                rtol,
                preconditioner,
                scale,
                reported = report.exact_residuals[2],
                physical,
                tolerance = report.tolerance,
                energy = report.delta_field,
            ))
        end
        sub, subrows = build(T, direction, scale; rtol, preconditioner, subcycles = 2)
        @test step!(sub, subrows, h) === sub
        @test iszero(sub.last_report.energy_change) && all(iszero, sub.fields.E[1])
    end
end
