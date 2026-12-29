using HybridPlasmaPIC, Test
@assert realpath(pathof(HybridPlasmaPIC)) == realpath("src/HybridPlasmaPIC.jl")
@show VERSION pathof(HybridPlasmaPIC)
function pulse(T, n, component)
    d = length(n) - 1
    g = FourierGrid(n, T.(n))
    rows = [ParticleSet{length(n),T}(prod(n); q, m = 1) for q in (1, -1)]
    seed = zeros(T, n)
    for (j, I) in enumerate(CartesianIndices(n))
        seed[I] = I[end] == 1 ? 4608 : 0
        for p in rows
            p.weight[j] = 1
            p.id[j] = j
            for k in eachindex(n)
                p.x[k][j] = I[k] - 1 + (k == d ? T(1 / 4) : zero(T))
            end
        end
        component == :J && (rows[1].v[d][j] = seed[I])
    end
    st = ImplicitEMPICStepper(g, CIC(), rows; mobile = [true, false], c = 2)
    f = st.fields
    component == :J || copyto!(getproperty(f, component)[d], seed)
    init!(st, rows)
    h = ldexp(one(T), -precision(T) - 16)
    try
        step!(st, rows, h)
    catch e
        println((; T, n, component, rejection = sprint(showerror, e)))
        "check" in ARGS && rethrow()
        return
    end
    r = implicit_em_diagnostics(st).last_report
    discrepancy = maximum(abs, getproperty(f, component)[d] .- seed)
    println((; T, n, component, discrepancy, r.newton_iterations))
    if "check" in ARGS
        @test iszero(discrepancy) && iszero(r.newton_iterations)
        @test iszero(r.gauss) && iszero(r.magnetic_divergence) && iszero(r.continuity)
        @test f.J == f.Jraw
    end
end
@testset "Transverse trial" begin
    for T in (Float32, Float64), n in ((11, 3), (3, 11, 3)), field in (:E, :B, :J)
        pulse(T, n, field)
    end
end
