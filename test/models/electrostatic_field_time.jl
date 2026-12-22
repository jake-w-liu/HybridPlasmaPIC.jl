# Temporary: the time of the charge input of the electrostatic field before and after a change.
using HybridPlasmaPIC, Random, Test
const H = HybridPlasmaPIC

function residual(background, value, charge)
    return abs(background) >= abs(value) ? -value - (charge - background) :
           background - (charge + value)
end
function former!(work, density, background::T, bounds) where {T}
    sensitive = false
    rounded = false
    check_translation = !iszero(background) && H._boris_accuracy_mode()
    @inbounds for I in eachindex(work, density)
        value = density[I]
        charge = background - value
        work[I] = charge
        sensitive |= H._em_density_difference_sensitive(value, background, charge, bounds)
        rounded |=
            check_translation &&
            !sensitive &&
            !rounded &&
            !iszero(residual(background, value, charge))
    end
    return sensitive || rounded
end
shortest(f) = minimum(_ -> (@elapsed f()), 1:30)

@testset "Time" begin
    for (T, n) in ((Float64, (64, 64, 64)), (Float32, (64, 64, 64)), (Float64, (256,)))
        g = FourierGrid(n, map(T, n))
        es = ElectrostaticPIC(g, 0)
        es.ne .= 1 .+ randn(Xoshiro(1), T, n) ./ 100
        bounds = H._em_density_transform_bounds(T, prod(n))
        former!(g.cbuf, es.ne, es.n0, bounds)
        H._em_poisson_background_input!(g.cbuf, es.ne, bounds)
        poisson_E!(es)
        before = shortest(() -> former!(g.cbuf, es.ne, es.n0, bounds))
        after = shortest(() -> H._em_poisson_background_input!(g.cbuf, es.ne, bounds))
        whole = shortest(() -> poisson_E!(es))
        @info "ns per cell" T n before = 1e9before / prod(n) after = 1e9after / prod(n) whole =
            1e9whole / prod(n)
        @test after > 0
    end
end
