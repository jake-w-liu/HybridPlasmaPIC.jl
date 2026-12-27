# One positive-weight marker of each ion on each NGP node. Self channels
# are active, but there are no pairs. Two opposite streams give zero E.
using HybridPlasmaPIC, Random

const H = HybridPlasmaPIC

function orbit(T, split, reverse)
    g = FourierGrid((4,), (T(4),))
    speeds = (T(0.25), T(-0.25))
    ions = map(collect(speeds)) do speed
        ps = ParticleSet{1,T}(4)
        ps.x[1] .= (0:3) .+ T(0.25)
        fill!(ps.v[1], speed)
        fill!(ps.weight, T(0.5))
        ps
    end
    inner = HybridStepper(g, HybridModel(IsothermalElectrons(0.1)), NGP(), 0)
    fill!(inner.fields.B[3], one(T))
    st = CollisionalHybridStepper(
        inner,
        ions;
        dt = T(1 / 3),
        rng = Xoshiro(593),
        epsilon0 = 1,
        weight_to_number = 1,
        coulomb_log = [1 0; 0 1],
        variable_intervals = true,
        split,
    )
    init!(st, ions)
    rng = copy(st.rng)
    steps = reverse ? (T(1 / 6), T(1 / 3)) : (T(1 / 3), T(1 / 6))
    h, b = Float64.(steps)
    # With unit B the Euler prime and the full Cayley kick multiply to
    # (1 + i h/2) (1 - i h/2)/(1 + i h/2). The result is forward Euler.
    turn(s) = cis(-2atan(s / 2))
    initial = split === :coulomb_field_coulomb ? 1 - im * h / 2 : turn(h / 2)
    later = split === :coulomb_boris_coulomb ? turn(h / 2) * turn(b / 2) : turn((h + b) / 2)
    expected = (initial, initial * later)
    marker = first(ions)
    field = (zero(T), zero(T), one(T))
    electric = (zero(T), zero(T), zero(T))
    factor = H._validated_boris_factor(marker)
    samples = map(eachindex(steps)) do i
        step!(st, ions, steps[i])
        @assert all(a -> all(iszero, a), inner.fields.E)
        @assert st.rng == rng
        z = complex.(marker.v[1], marker.v[2]) ./ first(speeds)
        err = maximum(abs, z .- expected[i])
        @assert err <= 64eps(T)
        first(z)
    end
    # Undo only the field rotations of the two joined intervals. There is
    # no inverse of a general stochastic scattering step.
    v = ntuple(i -> first(marker.v[i]), 3)
    undo(t) = H._collisional_hybrid_phase_kick(v, electric, field, factor, -t)
    if split === :coulomb_boris_coulomb
        v = undo(steps[2] / 2)
        v = undo(steps[1] / 2)
    else
        v = undo(sum(steps) / 2)
    end
    v = undo(steps[1] / 2)
    defect = abs(complex(v[1], v[2]) / first(speeds) - 1)
    gain = abs2(first(samples)) - 1
    if split === :coulomb_field_coulomb
        @assert abs(gain - (h / 2)^2) <= 64eps(T)
        @assert defect > 1e-3
    else
        @assert abs(gain) <= 64eps(T)
        @assert defect <= 64eps(T)
    end
    println((; T, reverse, split, gain, defect, samples))
end

for T in (Float32, Float64), reverse in (false, true)
    for split in (:coulomb_field_coulomb, :coulomb_boris_coulomb, :coulomb_joined_boris_coulomb)
        orbit(T, split, reverse)
    end
end
