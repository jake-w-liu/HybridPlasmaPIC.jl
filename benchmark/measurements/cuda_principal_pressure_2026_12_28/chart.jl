using Test
function seam(depth)
    T = Float32
    n = (4, 4)
    ion = ParticleSet{2,T}(prod(n))
    for (i, I) in enumerate(CartesianIndices(n))
        ion.x[1][i] = I[1] - 1
        ion.x[2][i] = I[2] - 1
        ion.v[1][i] = -ldexp(one(T), 3 - depth)
    end
    st = init!(
        cuda_hybrid_stepper(
            n,
            T.(n),
            HybridModel(IsothermalElectrons(0.0f0)),
            resident(ion);
            shape = CIC(),
            dt = 0.125f0,
            particle_coordinates = :compensated,
        ),
    )
    st = step!(st)
    snapshot = cuda_hybrid_host_snapshot(st)
    field = zeros(T, n)
    field[4, :] .= ldexp(one(T), depth)
    force = cu._ch_scope(st) do
        m = only(st.motion)
        chart = cu._cx_chart(st, only(st.species).x, m, :accepted)
        cu._cx_gather!(st, m, chart, st.fields, map(resident, (field, field, field)))
        first(Array(m.Ep[1]))
    end
    println((
        depth = depth,
        T = T,
        public_position = only(snapshot.species).x[1][1],
        tail = only(snapshot.offsets)[1][1],
        expected = 1.0,
        actual = force,
    ))
    flush(stdout)
    @test only(snapshot.offsets)[1][1] == -ldexp(1.0, -depth)
    @test force == 1.0f0
end
@testset "Compensated CIC seam" begin
    for d in (27, 50, 60)
        seam(d)
    end
end
