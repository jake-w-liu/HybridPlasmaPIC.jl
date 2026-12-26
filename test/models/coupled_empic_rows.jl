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

@testset "The extra Maxwell correction bounds a resolved vacuum wave" begin
    # The third mode is the highest non-Nyquist mode on the eight-point
    # grid of length four. E_y = B_z travels to the right at c = 1.
    h = 1 / 4
    z = -im * (3π / 2) * h
    wave = cispi.(3 .* (0:7) ./ 4) ./ 64
    function propagate(pair)
        es, ps = marker(; start = false, v = (0, 0, 0), error_control = control(; pair))
        es.Ey .= es.Bz .= real.(wave)
        init_empic!(es, ps)
        step_empic!(es, ps, h)
        row = only(electromagnetic_diagnostics(es, ps).last_error_control_report.intervals)
        @test row.dt == h
        @test es.Ey ≈ es.Bz
        @test iszero(row.work.work_used)
        return es.Ey, row
    end
    original, a = propagate(:projected_euler_heun_v1)
    corrected, b = propagate(:projected_euler_heun_icn_v1)
    heun = 1 + z + z^2 / 2
    @test original ≈ real.(wave .* heun)
    @test corrected ≈ real.(wave .* (heun + z^3 / 4))
    @test b.work.field_defect < 0 < a.work.field_defect
    @test b.costs.fft_calls > a.costs.fft_calls
    @test b.costs.deposits == a.costs.deposits
    @test b.costs.force_evals == a.costs.force_evals
    @test b.rows.predictor == a.rows.high
end

@testset "Empty and scaled component errors" begin
    norm = H._ec_component_norm
    @test iszero(norm(Q[], Q[], Q[], Q[], 1, 0))
    e = Q[0, -1 // 3, 1 // 4]
    x = Q[0, 10, -1]
    @test norm(e, x, x, x, 1 / 2, 0) == 2 // 3
    @test norm(e, x, x, x, 1 / 2, 1 / 2) == 1 // 4
end
