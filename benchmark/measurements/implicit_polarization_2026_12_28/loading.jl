using HybridPlasmaPIC, Test
import CUDA
include(joinpath(@__DIR__, "src/test/device/support/cuda_implicit_yee_em.jl"))
# Circular mode exp(iπ j/2). For subcell f the independent cardinal
# multiplier is [4−6f²+2f³+i(6f−2f³)]/6. Its squared modulus integrates
# to 136/315 over a uniform subcell ensemble.
response(f) = ((4 - 6 * f^2 + 2 * f^3)^2 + (6 * f - 2 * f^3)^2) / 36
@assert response(0 // 1) == 4 // 9 && response(1 // 2) == 121 // 288
function ensemble(count, sign; amplitude = 0x1p-12)
    p = ParticleSet{1,Float64}(8count; q = -1, m = 1)
    p.x[1] .= [j + (r - 0.5) / count for j = 0:7 for r = 1:count]
    p.weight .= 1 / count
    mode = cispi.((0:7) ./ 2)
    E = (zeros(8), amplitude .* real.(mode), amplitude * sign .* imag.(mode))
    h = 0.125
    st = init!(
        cuda_implicit_yee_em_stepper(
            (8,),
            (8.0,),
            resident(p);
            dt = h,
            c = 1.0,
            E = map(device, E),
            background_charge = 1.0,
            atol = 5e-15,
            rtol = 1e-14,
        ),
    )
    step!(st)
    a = snapshot(st)
    @test max(a.latest.gauss, a.latest.continuity, abs(a.latest.work[1] + a.latest.work[5])) < 1e-11
    close = a.fields.E[2][1]
    measured = 4 / h^2 * (amplitude - close) / (amplitude + close) - 2
    exact = sum(response((2r - 1) // (2count)) for r = 1:count) / count
    @test abs(measured - exact) < 1e-8
    return (; count, sign, amplitude, measured, exact, err = abs(measured - 136 / 315))
end
@testset "Subcell loading with fixed grid and time" begin
    for sign in (-1, 1)
        values = map(p -> ensemble(p, sign), (2, 4, 8, 16))
        errors = map(x -> x.err, values)
        orders = log2.(errors[1:3] ./ errors[2:4])
        refs = map(x -> abs(x.exact - 136 // 315), values)
        predicted = log2.(refs[1:3] ./ refs[2:4])
        println((; values, orders, predicted))
        @test all(abs.(orders .- predicted) .< 0.05)
        @test 3.9 < orders[end] < 4.1
        check = ensemble(16, sign; amplitude = 0x1p-13)
        @test abs(check.measured - values[end].measured) < 1e-8
    end
end
