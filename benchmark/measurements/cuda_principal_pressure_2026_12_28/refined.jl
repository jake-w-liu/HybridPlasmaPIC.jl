using Test
function wave(T, k, r, sign, op)
    n = (4, 4)
    period = T.(n)
    ps = ParticleSet{2,T}(16)
    for (i, I) in enumerate(CartesianIndices(n))
        ps.x[1][i] = I[1] - 1
        ps.x[2][i] = I[2] - 1
        ps.v[1][i] = 1
    end
    mode = [cispi((i + sign * j) / 2) for i = 0:3, j = 0:3]
    p = T.(1 .+ real.(mode) ./ 4)
    b = (ones(T, n), ones(T, n), zeros(T, n))
    law = FieldAlignedConductingElectrons{T}(2; κ_parallel = k, κ_perpendicular = r)
    eig = sign == 1 ? k : r
    lambda = op === :spectral ? eig * pi^2 / 2 : 2eig + k + r
    z = -lambda - im * pi / 2
    exact = 1 .+ real.(mode .* exp(z)) ./ 4
    err = Float64[]
    poly = Float64[]
    for nb in (2, 4, 8)
        st = init!(
            cuda_hybrid_stepper(
                n,
                period,
                HybridModel(law),
                resident(ps);
                shape = NGP(),
                dt = one(T),
                NB = nb,
                B = map(resident, b),
                pe = resident(p),
                heat_operator = op,
            ),
        )
        u = z / nb
        amp = (1 + u * (1 + u * (1 / 2 + u * (1 / 6 + u / 24))))^nb
        reference = 1 .+ real.(mode .* amp) ./ 4
        dv = cu._ch_scope(st) do
            g = st.candidate
            cu._cx_evolve_pressure!(st, g.B, g.pe, st.fields.opening, st.dt)
            @test maximum(map((a, y) -> maximum(abs, Array(a) .- y), g.B, b)) <= 32eps(T)
            Array(g.pe)
        end
        @test abs(sum(Float64, dv) - prod(n)) <= 32eps(T) * prod(n)
        push!(poly, maximum(abs, dv - reference) / eps(T))
        @test poly[end] <= 32
        push!(err, maximum(abs, dv - exact))
    end
    orders = log2.(err[1:2] ./ err[2:3])
    println((
        wave = T,
        op = op,
        k1 = k,
        k2 = r,
        dir = sign,
        polynomial_eps = poly,
        err = err,
        orders = orders,
    ))
    flush(stdout)
    @test minimum(orders) > 3.7
end
@testset "Oblique pressure advection and conductive RK4" begin
    for T in (Float32, Float64),
        (k, r) in ((1 / 8, 1 / 32), (1 / 32, 1 / 8)),
        s in (-1, 1),
        op in (:spectral, :paired_faces)

        wave(T, k, r, s, op)
    end
end
