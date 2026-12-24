# Expected numbers of reactions, without the simulated model. Electrons have the mass one.

"""
    _ladder_populations(energy, binding, area, stock, times; steps = 4096)

Return the shares of the electrons that have ionized 0, 1, 2, ... times, and the remaining stock of
neutrals in the last row, with one column for each of the `times`. Each ionization costs an electron
the energy `binding`, and one with that energy or less ionizes no more. The electrons start with
`energy` and a density of one, and the neutrals at rest with the density `stock`. The method of
Runge and Kutta takes `steps` steps in a unit of time.
"""
function _ladder_populations(energy, binding, area, stock, times; steps = 4096)
    last_level = ceil(Int, energy / binding) - 1
    speeds = [sqrt(2 * (energy - level * binding)) for level = 0:last_level]
    speeds[end] = 0
    function rate(y)
        reactions = area * y[end] .* speeds .* y[1:end-1]
        return [[0; reactions[1:end-1]] .- reactions; -sum(reactions)]
    end
    y, taken = [1.0; zeros(last_level); stock], 0
    return stack(times) do time
        while taken < round(Int, time * steps)
            h = 1 / steps
            a = rate(y)
            b = rate(y .+ h / 2 .* a)
            c = rate(y .+ h / 2 .* b)
            d = rate(y .+ h .* c)
            y = y .+ h / 6 .* (a .+ 2b .+ 2c .+ d)
            taken += 1
        end
        y
    end
end

"""
    _warm_reactions(speed, spread, binding, depth; intervals = 20_000)

Return the probability that an electron with this `speed` along x ionizes a neutral of a gas at rest
whose velocities have the standard deviation `spread` in each direction. Also return the mean of the
velocity of the target along x, which counts as zero without a reaction. `depth` is the density times the area times
the duration. Only pairs whose relative speed w has w²/2 > `binding` react.
"""
function _warm_reactions(speed, spread, binding, depth; intervals = 20_000)
    # The distribution of w for a Maxwellian gas, and the mean of the target along x for each w.
    gauss(x) = exp(-(x / spread)^2 / 2) / (spread * sqrt(2π))
    density(w) = w / speed * (gauss(w - speed) - gauss(w + speed))
    function target(w)
        a = speed * w / spread^2
        return speed - w * (coth(a) - 1 / a)
    end
    reaction(w) = -expm1(-depth * w)
    # Simpson's rule from the threshold to where nothing is left of the distribution.
    low = sqrt(2 * binding)
    high = max(speed, low) + 12 * spread
    nodes = range(low, high; length = intervals + 1)
    weights = [i in (1, intervals + 1) ? 1 : iseven(i) ? 4 : 2 for i = 1:intervals+1]
    integral(f) = step(nodes) / 3 * sum(weights .* f.(nodes))
    return (
        probability = integral(w -> density(w) * reaction(w)),
        target = integral(w -> density(w) * reaction(w) * target(w)),
    )
end
