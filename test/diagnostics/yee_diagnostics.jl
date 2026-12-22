# Energy, energy flux and work of the Yee fields against rational sums.
using HybridPlasmaPIC, Test, Main.TestSupport
include("../fields/support/yee.jl")
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

squares(F) = sum(a -> sum(abs2, Q.(a)), F)

"Mean of the samples around a place. Beyond a conducting wall there are none."
function mean(F, g, electric, c, s)
    steps = map(d -> iseven(s[d]) == nodal(electric, c, d) ? (0,) : (-1, 1), eachindex(s))
    around = [sample(F, g, electric, c, s .+ by) for by in Iterators.product(steps...)]
    found = filter(!isnothing, vec(around))
    return sum(found) / length(found)
end

"The energy flux c² E×B at a place."
function poynting(E, B, g, c, s, minus = -)
    e, b = [mean(E, g, true, i, s) for i = 1:3], [mean(B, g, false, i, s) for i = 1:3]
    flux(i) = (j = mod1(i + 1, 3); k = mod1(i + 2, 3); minus(e[j] * b[k], e[k] * b[j]))
    return Q(c)^2 .* map(flux, (1, 2, 3))
end

# Speeds, spacings and fields for which squares or products leave the range of the numbers.
# The fields lie at the largest or smallest numbers when `power` is 1 or -1.
const EXTREMES = (
    (speed = 0, spacing = 0, electric = 0, magnetic = 0),
    (speed = 0, spacing = 1, electric = -1, magnetic = -1),
    (speed = 0, spacing = -1, electric = 1, magnetic = 1),
    (speed = -1, spacing = 0, electric = 0, magnetic = 1),
    (speed = 1, spacing = 0, electric = 1, magnetic = -1),
    (speed = 0, spacing = 0, electric = 1, magnetic = -1.75),
    (speed = 0, spacing = 0, electric = -1.75, magnetic = 1),
)
power(T, x) = ldexp(one(T), round(Int, (T === Float32 ? 80 : 600) * x))

@testset "Energy and its flux, $T, $(length(n)) dimensions, $extreme" for T in (Float32, Float64),
    (n, dx, boundaries) in GRIDS,
    extreme in EXTREMES

    scale = map(x -> power(T, x), extreme)
    g = grid(T, n, dx .* scale.spacing, boundaries)
    model = MaxwellVacuum(g; c = 1.25scale.speed)
    (; E, B) = fill_fields!(model.fields, scale.electric, scale.magnetic, g)
    c, volume = Q(model.c), prod(Q, g.dx)
    energy = volume / 2 * (squares(E) + c^2 * squares(B))
    @test agrees(em_field_energy(model), energy, energy)

    exact(s) = poynting(E, B, g, c, s)
    bound(s) = poynting(sizes(E), sizes(B), g, c, s, +)
    S = yee_poynting(model)
    for I in CartesianIndices(S[1])
        s = 2 .* Tuple(I) .- 1
        @test all(agrees.(map(a -> a[I], S), exact(s), bound(s)))
    end
    flux = yee_poynting_flux(model)
    for d in eachindex(n), side = 1:2
        face = CartesianIndices(Base.setindex(n, 1, d))
        places = [Base.setindex(2 .* Tuple(I) .- 1, (side - 1) * 2n[d], d) for I in face]
        area = (-1)^side * volume / Q(g.dx[d])
        total, most = sum(s -> exact(s)[d], places), sum(s -> bound(s)[d], places)
        @test agrees(flux[d][side], area * total, abs(area) * most, 8 + length(places))
    end

    length(n) == 1 || continue
    dt = maxwell_cfl(model) / 2
    curls = (Q(dt) * c / 2)^2 * squares(curl(E, g, true))
    invariant = energy - volume / 2 * curls
    @test agrees(yee_modified_energy(model, dt), invariant, energy + volume / 2 * curls, 16)
    new, impulse = map(a -> 3 .* a ./ 4, E), map(a -> reverse(a) .* scale.magnetic, E)
    work(old, new, p) = volume / 2 * sum(c -> sum(Q.(p[c]) .* (Q.(old[c]) .+ Q.(new[c]))), 1:3)
    most = work(sizes(E), sizes(new), sizes(impulse))
    @test agrees(yee_source_work(E, new, impulse, g), work(E, new, impulse), most, 16)
end

@testset "A current takes its work from the invariant of the field" begin
    for (n, dx, boundaries) in GRIDS[1:2]
        model = MaxwellVacuum(grid(Float64, n, dx, boundaries))
        (; E) = fill_fields!(model.fields, 1, 1, model.g)
        old, impulse, dt = deepcopy(E), map(a -> reverse(a) ./ 8, E), maxwell_cfl(model) / 2
        before = yee_modified_energy(model, dt)
        step_maxwell!(model, dt, impulse)
        work = yee_source_work(old, E, impulse, model.g)
        @test abs(work) > before / 100
        @test yee_modified_energy(model, dt) + work ≈ before rtol = 16eps()
    end
end

@testset "Invalid fields are refused" begin
    g = grid(Float64, (3,), (1,), (:pec,))
    function changed(f, change!)
        model = MaxwellVacuum(g)
        change!(model.fields)
        return () -> f(model)
    end
    infinite!(fields) = fields.B[2][1] = Inf
    on_wall!(fields) = fields.E[3][1] = 1
    energy(model) = yee_modified_energy(model, 0.25)
    E = YeeFields(g).E
    check_inputs(
        (
            "must be finite" => changed(f, infinite!) for
            f in (em_field_energy, yee_poynting, yee_poynting_flux, energy)
        )...,
        (
            "zero tangential E and normal B" => changed(f, on_wall!) for
            f in (em_field_energy, yee_poynting, yee_poynting_flux, energy)
        )...,
        "dt must be finite" => () -> yee_modified_energy(MaxwellVacuum(g), 0),
        "below the Maxwell CFL limit" => () -> yee_modified_energy(MaxwellVacuum(g), 1),
        "wrong shape" => () -> yee_source_work(E[[2, 2, 3]], E, E, g),
        "wrong shape" => () -> yee_source_work(E, E[[2, 2, 3]], E, g),
        "three current arrays" => () -> yee_source_work(E, E, nothing, g),
    )
end
