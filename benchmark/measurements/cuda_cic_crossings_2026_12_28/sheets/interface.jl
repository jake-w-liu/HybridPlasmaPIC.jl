# Check source parsing and all full-lattice comparisons without loading CUDA.
include("trajectory.jl")
println((;
    VERSION,
    threads = Threads.nthreads(),
    blas = BLAS.get_num_threads(),
    package = pathof(HybridPlasmaPIC),
))
function synthetic(D, T, case, m, eta, pair)
    rows = fullrows(Val(D), T, case, m, eta, pair)
    ref = particles(D, case, m, :TSC, (eta,); pair)
    proper = case === :classical ? nothing : map(p -> deepcopy(p.v), rows)
    initial = sheet(D, case, m, (eta,))
    for (s, r) in enumerate(rows)
        @test sum(Float64, r.weight) == SIDE^D / length(rows)
        @test r.q == (s == 1 ? -1 : 1) && r.m == 1
        n = ntuple(_ -> m, D)
        for (i, I) in enumerate(CartesianIndices(n))
            j = mod1(sum(Tuple(I)) - D + 1, m) + (s - 1) * m
            for d = 1:D
                r.x[d][i] = T(mod(Float64(r.x[d][i]) + ref.x[d, j], SIDE))
            end
            for d = 1:3
                r.v[d][i] = T(ref.v[d, j])
                proper === nothing || (proper[s][d][i] = T(ref.u[d, j]))
            end
        end
    end
    result = measured(rows, proper, m, eta, ref)
    @test maximum(result.errors) < (T === Float32 ? 6e-5 : 1e-9)
    if !pair
        theory = exact(D, case, m, (eta,))
        cont = measured(rows, proper, m, eta, theory)
        a = case === :classical ? 2 : 3
        @test maximum(abs, cont.errors[1:a] .- err(ref, theory)[1:a]) <
              (T === Float32 ? 6e-5 : 1e-9)
    end
    rows[1].v[1][1] += T(AMP / 64)
    @test maximum(measured(rows, proper, m, eta, ref).errors) > 0.01
end
function validparse(ex)
    !(ex isa Expr) && return true
    !(ex.head in (:incomplete, :error)) && all(validparse, ex.args)
end
@testset "Driver syntax and synthetic lattice indexing" begin
    for filename in ("device.jl", "sheet.jl", "trajectory.jl")
        @test validparse(Meta.parseall(read(joinpath(@__DIR__, filename), String)))
    end
    for T in (Float32, Float64), case in CASES, D = 1:3, pair in (false, true)
        eta = case === :classical || pair ? 0.5 : 0.0
        synthetic(D, T, case, D == 1 ? 128 : 16, eta, pair)
    end
end
