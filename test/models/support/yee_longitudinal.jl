# Clouds and the field along a closed line, replayed in exact arithmetic. Every stored number is
# rounded once.
include("../../coupling/support/yee_cloud.jl")
include("saved_states.jl")

diagnose(st::YeeLongitudinalPIC, species) = yee_longitudinal_diagnostics(st, species)
diagnose(st::YeeImpactLongitudinalPIC, species) = yee_impact_longitudinal_diagnostics(st, species)
diagnose(st::YeeAbsorbingLongitudinalPIC, species) =
    yee_absorbing_longitudinal_diagnostics(st, species)

function population(T, x, v = 0; q = 0, m = 1, weight = 1)
    ps = ParticleSet{1,T}(length(x); q, m)
    ps.x[1] .= x
    ps.v[1] .= v
    ps.weight .= weight
    return ps
end

same(a, b) = isempty(differences(contents(a), contents(b)))
kinetic(ps::ParticleSet) = Q(ps.m) / 2 * sum(Q.(ps.weight) .* Q.(ps.v[1]) .^ 2; init = Q(0))
kinetic(species) = sum(kinetic, species; init = Q(0))
field_energy(st, Ex) = Q(st.g.dx[1]) / 2 * sum(abs2, Q.(Ex))
work(st, old, new, impulse) = Q(st.g.dx[1]) / 2 * sum(Q.(impulse) .* (Q.(old) .+ Q.(new)))

"The field of the plates, the background and the particles at the start."
function initial_field(st, species)
    centres = cell(st.g) .* ((1:st.g.n[1]) .- 1 // 2)
    behind = cumsum(charge(st.g, species, st.shape))[1:(end-1)]
    return Q(st.left_plate_charge) .+ Q(st.background_charge) .* centres .+ behind
end

"What each node lacks for Gauss's law."
function gauss(st, species, Ex, left, right)
    background = Q(st.background_charge) * cell(st.g) .* [1 // 2; ones(Int, st.g.n[1] - 1); 1 // 2]
    source = charge(st.g, species, st.shape) .+ background
    source[1] += left
    source[end] += right
    return diff([0; Q.(Ex); 0]) .- source
end

"The field that a cloud at `x` feels."
function pull(st, Ex, x)
    h, a = cell(st.g), half_width(st.shape)
    return Q(st.g.dx[1]) * sum(Q.(Ex) .* slope.(Q(x), 0:(st.g.n[1]-1), h, a))
end

"Half a kick, a drift of the exact duration `h`, the current and half a kick."
function interval(st, species, Ex, h)
    T, L, after = eltype(Ex), st.g.L[1], deepcopy(species)
    kick!(ps, Ex) =
        ps.v[1] .= Q.(ps.v[1]) .+ h / 2 * Q(ps.q) / Q(ps.m) .* pull.(Ref(st), Ref(Ex), ps.x[1])
    # A drift that ends within the rounding of a wall ends on it.
    ended(x) = x < 8eps(L) ? zero(T) : x > L - 8eps(L) ? L : x
    for ps in after
        kick!(ps, Ex)
        ps.x[1] .= ended.(T.(Q.(ps.x[1]) .+ h .* Q.(ps.v[1])))
    end
    places(species) = [ps.x[1] for ps in species]
    impulse = T.(current(st.g, species, places(species), places(after), st.shape))
    new = T.(Q.(Ex) .- Q.(impulse))
    foreach(ps -> kick!(ps, new), after)
    return after, new, impulse
end

"""
Compare the energies after a step with exact sums. `work` is what the field gave, `defect` the
gain of the particles that it does not explain, and `received` what the walls took.
"""
function check_energies(st, species, before, old; work, defect, received = Q(0))
    d, new, T = diagnose(st, species), st.fields.E[1], eltype(old)
    live = kinetic(species) + field_energy(st, new)
    gone = kinetic(before) + field_energy(st, old)
    near(value, exact) = abs(Q(value) - exact) <= 8 * Q(eps(T)) * (live + gone + received)
    @test near(d.kinetic_energy, kinetic(species))
    @test near(d.field_energy, field_energy(st, new))
    @test em_field_energy(st) == d.field_energy
    @test near(d.last_work, work)
    @test near(d.last_energy_defect, defect)
    st isa YeeLongitudinalPIC && return d
    @test near(d.last_physical_energy_change, live - gone)
    @test near(d.last_total_energy_defect, live - gone + received)
    return d
end

# In a step this short, a particle at the largest speed still reaches a wall from this place.
const SHORT = nextfloat(0.0)
const BESIDE = 2.0^(exponent(SHORT) + 1022)

"Position and velocity after each number of steps that share one duration."
function finals(start, duration, numbers)
    return map(numbers) do number
        st, ps = start()
        foreach(_ -> step!(st, ps, duration / number), 1:number)
        return [ps.x[1]; ps.v[1]]
    end
end
