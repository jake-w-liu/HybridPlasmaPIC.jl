# The row receipt is the represented field minus the complete Maxwell update.
using HybridPlasmaPIC, Test
include("support/coupled_empic.jl")

@testset "The two stages share one rounding of each Maxwell row" begin
    es, species = marker(; Ex = 1, Bz = -1, c = 3)
    fill!(es.Ey, 1 / 8)
    fill!(es.Jx, 1 / 7)
    fill!(es.Jy, 1 / 5)
    before = H._ec_snapshot(es, species).fields
    function derivatives(value)
        part = [(fill(value, length(es.Ex)), Q(1))]
        return (electric = (part,), magnetic = (empty(part), part))
    end
    # Two large opposite inputs leave a nonzero remainder after averaging.
    a, b = 1.0, -prevfloat(1.0)
    stages = (derivatives(a), derivatives(b))
    h = 1 / 8
    rows = H._empic_full_time_field_update!(es, before, stages, (Q(1 / 2), Q(1 / 2)), h)
    curl = (Q(a) + Q(b)) / 2
    for i in eachindex(es.Ex)
        @test rows.electric[1][i] == Q(es.Ex[i]) - Q(before.Ex[i]) + Q(h) * Q(es.Jx[i])
        @test rows.electric[2][i] ==
              Q(es.Ey[i]) - Q(before.Ey[i]) + Q(h) * (Q(es.Jy[i]) - 9curl)
        @test rows.magnetic[1][i] == Q(es.Bz[i]) - Q(before.Bz[i]) + Q(h) * curl
    end
    @test !iszero(first(rows.magnetic[1]))
    huge = (derivatives(floatmax()),)
    @test H._empic_full_time_field_update!(es, before, huge, (Q(1),), 1.0) === nothing
end

@testset "Empty and scaled component errors" begin
    norm = H._ec_component_norm
    @test iszero(norm(Q[], Q[], Q[], Q[], 1, 0))
    e = Q[0, -1 // 3, 1 // 4]
    x = Q[0, 10, -1]
    @test norm(e, x, x, x, 1 / 2, 0) == 2 // 3
    @test norm(e, x, x, x, 1 / 2, 1 / 2) == 1 // 4
end
