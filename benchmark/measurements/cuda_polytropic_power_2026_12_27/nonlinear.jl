include("wave.jl")
include("symbol.jl")

# D1 longitudinal motion at zero B. Form a dense spatial derivative
# and a fresh distance matrix each step. No solver shape, Fourier,
# particle, interpolation or deposition code enters this reference.
function independent(n, steps, amplitude, origin)
    k = collect(0:n-1)
    phase = (k .+ origin) ./ n
    weight(r) = r < 0.5 ? 0.75 - r^2 : 0.5 * max(0.0, 1.5 - r)^2
    function fields(x)
        W = [weight(abs(rem(n * p - i, n, RoundNearest))) for i in k, p in x]
        density = vec(sum(W; dims = 2))
        pressure = inv(5 / 3) .* density .^ (5 / 3)
        E = -(D * pressure) ./ density
        return (; W, density, pressure, E)
    end
    D = [
        i == j ? 0.0 : pi * (-1.0)^(i - j) * cospi((i - j) / n) / sinpi((i - j) / n) for i in k,
        j in k
    ]
    @test maximum(abs, D * sinpi.(2 .* k ./ n) - 2pi .* cospi.(2 .* k ./ n)) < 1e-12
    h = 1 / (4steps)
    x = copy(phase)
    v = amplitude .* sinpi.(2 .* phase)
    f = fields(x)
    for j = 1:steps
        kick = j == 1 ? h / 2 : h
        v .+= kick .* (f.W' * f.E)
        x .= mod.(x .+ h .* v, 1.0)
        f = fields(x)
    end
    return (; f..., x, v)
end

@testset "One marker at a TSC knot and at a node" begin
    for n in (16, 32), steps in (n, 4n), phase in (0.5, 0.0)
        discrepancies = map((1 / 128, 1 / 1024, 1 / 8192)) do amplitude
            device_run = wave(Float64, 5 / 3, n, amplitude; ppc = 1, steps, phase, detail = true)
            reference = independent(n, steps, amplitude, phase)
            p = only(device_run.state.species)
            f = device_run.state.fields
            full_error = maximum((
                maximum(abs, map(x -> rem(x, 1.0, RoundNearest), only(p.x) .- reference.x)),
                maximum(abs, p.v[1] .- reference.v),
                maximum(abs, f.E[1] .- reference.E),
                maximum(abs, f.n .- reference.density),
                maximum(abs, f.pe .- reference.pressure),
            ))
            @test full_error < 2e-10
            small = symbol(n, 1, 1 / 4, steps, device_run.c; origin = phase)
            linear_error = maximum(
                t -> abs(getproperty(device_run, t) - getproperty(small, t)),
                (:density, :pressure, :velocity),
            )
            println((; n, steps, phase, amplitude, full_error, linear_error))
            flush(stdout)
            linear_error
        end
        orders = log.(8, discrepancies[1:end-1] ./ discrepancies[2:end])
        println((; n, steps, phase, orders))
        if phase == 0.5
            @test all(o -> 0.9 < o < 1.1, orders)
        else
            @test minimum(orders) > 1.7
            @test discrepancies[2] < 1e-5
        end
        @test last(discrepancies) < 1e-5
    end
end
