# Charge on the nodes of a closed line, the current along paths and the field that acts back.
using HybridPlasmaPIC, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

half_width(::CIC) = Q(0)
half_width(cloud) = Q(cloud.half_width)

# A cloud of half width `a` has the density (a - |u|)/a². It is cut where it meets the ends of
# cell `e`, so that its product with a linear function is integrated exactly.
density(u, a) = (a - abs(u)) / a^2
function pieces(x, e, h, a)
    cuts = sort(unique([-a, 0, a, clamp(e * h - x, -a, a), clamp((e + 1) * h - x, -a, a)]))
    return zip(cuts[1:(end-1)], cuts[2:end])
end

"Part of a cloud at `x` that belongs to the nodes above cell `e`. Cells count from zero."
function above(x, e, h, a)
    rise(y) = clamp(y / h - e, 0, 1)
    iszero(a) && return rise(x)
    simpson(f, l, r) = (r - l) / 6 * (f(l) + 4f((l + r) / 2) + f(r))
    return sum(simpson(u -> density(u, a) * rise(x + u), l, r) for (l, r) in pieces(x, e, h, a))
end

"The change of `above` with the place."
function slope(x, e, h, a)
    inside(u) = e * h < x + u < (e + 1) * h
    middles = ((r - l, (l + r) / 2) for (l, r) in pieces(x, e, h, a))
    return sum(width * density(u, a) * inside(u) for (width, u) in middles) / h
end

line(T) = YeeGrid((5,), (T(3.3),))
cell(g) = Q(g.L[1]) / g.n[1]
function charge(g, species, shape)
    h, a, n = cell(g), half_width(shape), g.n[1]
    part(x, e) = e < 0 ? 1 : e == n ? 0 : above(x, e, h, a)
    node(ps, i) = sum(Q.(ps.weight) .* map(x -> part(Q(x), i - 1) - part(Q(x), i), ps.x[1]))
    return [sum(ps -> Q(ps.q) * node(ps, i), species) for i = 0:n]
end
function current(g, species, old, new, shape)
    h, a = cell(g), half_width(shape)
    moved(x, y, e) = above(Q(y), e, h, a) - above(Q(x), e, h, a)
    flux(ps, x, y, e) = Q(ps.q) * sum(Q.(ps.weight) .* moved.(x, y, e))
    return [sum(flux(ps, x, y, e) for (ps, x, y) in zip(species, old, new)) for e = 0:(g.n[1]-1)]
end

"Particles on both walls, on a node and inside cells. Another place for each of them."
function particles(T; q = 1.5, weight = 1 / 8)
    L = T(3.3)
    ps = ParticleSet{1,T}(6; q, m = 1)
    ps.x[1] .= (0, 0.4, 2 * (L / 5), 1.7, 2.9, L)
    ps.weight .= weight .* (1:6)
    # Within a cell, over several cells in both directions, from wall to wall and at rest.
    return ps, T[0.5, 0.1, 3.1, 0.3, 2.9, 0]
end

# Rounding errors are bounded by the sum of all charges. Clouds are rounded only once.
function near(value::Vector{T}, exact, species, shape) where {T}
    shape isa CIC || return value == T.(exact)
    most = sum(ps -> abs(Q(ps.q)) * sum(Q, ps.weight), species)
    return maximum(abs, Q.(value) .- exact) <= 4 * Q(eps(T)) * most
end

@testset "Charge and current, $T, $(nameof(typeof(shape)))" for T in (Float32, Float64),
    shape in (CIC(), YeeTriangularCloud(0.3), YeeTriangularCloud(1.5f0))

    g = line(T)
    work = YeeChargeWorkspace(g)
    first_kind, new = particles(T)
    second_kind, _ = particles(T; q = -2, weight = 0.3)
    old = copy(first_kind.x[1])
    second_kind.x[1] .= new
    for (species, before, after) in (
        (first_kind, old, new),
        ((first_kind, second_kind), (old, new), (new, old)),
        ([first_kind, second_kind], [old, new], [new, old]),
    )
        all_species = species isa ParticleSet ? (species,) : species
        rho, flux = fill(T(7), 6), fill(T(7), 5)
        @test yee_particle_charge!(rho, species, g, work; shape) === rho
        @test near(rho, charge(g, all_species, shape), all_species, shape)
        @test yee_longitudinal_impulse!(flux, species, before, after, g, work; shape) === flux
        paths = species isa ParticleSet ? ((before,), (after,)) : (before, after)
        @test near(flux, current(g, all_species, paths..., shape), all_species, shape)
    end

    Ex = T[1.5, -0.25, 0.75, 2, -1]
    h, a, dx = cell(g), half_width(shape), Q(g.dx[1])
    for (x, y) in zip(old, new)
        gain(e) = above(Q(y), e, h, a) - above(Q(x), e, h, a)
        @test yee_longitudinal_voltage(Ex, x, y, g; shape) == T(dx * sum(Q.(Ex) .* gain.(0:4)))
        shape isa CIC && continue
        push = dx * sum(Q.(Ex) .* slope.(Q(x), 0:4, h, a))
        @test yee_longitudinal_field(Ex, x, g; shape) == T(push)
    end
    shape isa CIC && continue
    # A cloud that disappears at a wall leaves its charge on the wall.
    for (side, wall) in ((1, Q(0)), (2, Q(g.L[1])))
        left = [3 * ((side == 2) - above(wall, e, h, a)) for e = 0:4]
        @test H._yee_cloud_death_sums(Q(3), side, g, shape) == [left; 0]
    end
end

@testset "Charges beyond the range of ordinary products, $T" for T in (Float32, Float64)
    g = line(T)
    work = YeeChargeWorkspace(g)
    tiny, huge = sqrt(floatmin(T)), sqrt(floatmax(T))
    for (q, weight) in ((tiny, tiny / 64), (huge, 1 / huge), (huge, huge))
        ps, new = particles(T; q, weight)
        # An opposite species leaves a small part of a charge that is too large by itself.
        other, _ = particles(T; q = -q, weight = weight * T(0.999))
        species, old = (ps, other), copy(ps.x[1])
        rho = yee_particle_charge!(zeros(T, 6), species, g, work)
        @test near(rho, charge(g, species, CIC()), species, CIC())
        flux = yee_longitudinal_impulse!(zeros(T, 5), species, (old, old), (new, new), g, work)
        @test near(flux, current(g, species, (old, old), (new, new), CIC()), species, CIC())
        q * weight < 1 || continue
        @test without_subnormals() do
            yee_particle_charge!(zeros(T, 6), species, g, work) == T.(charge(g, species, CIC()))
        end
    end
    ps, new = particles(T; q = huge, weight = huge)
    rho, flux, old = fill(T(7), 6), fill(T(7), 5), copy(ps.x[1])
    Ex = fill(floatmax(T), 5)
    check_inputs(
        "does not round to a finite" => () -> yee_particle_charge!(rho, ps, g, work),
        "does not round to a finite" =>
            () -> yee_longitudinal_impulse!(flux, ps, old, new, g, work),
        "does not round to a finite" => () -> yee_longitudinal_voltage(Ex, T(0), g.L[1], g),
    )
    @test all(==(7), rho) && all(==(7), flux)
end

@testset "Invalid particles, places and storage are refused" begin
    g, plane = line(Float64), YeeGrid((2, 2), (1.0, 1.0))
    ring = YeeGrid((5,), (3.3,); boundaries = (:periodic,))
    work, rho, flux = YeeChargeWorkspace(g), zeros(6), zeros(5)
    ps, new = particles(Float64)
    old, cloud = copy(ps.x[1]), YeeTriangularCloud(0.3)
    function deposit(change! = identity; out = rho, grid = g, store = work, options...)
        species = deepcopy(ps)
        change!(species)
        return () -> yee_particle_charge!(out, species, grid, store; options...)
    end
    path(; before = old, after = new, species = ps, out = flux) =
        () -> yee_longitudinal_impulse!(out, species, before, after, g, work)
    voltage(Ex = zeros(5), x = 0.0, y = 1.0; on = g) = () -> yee_longitudinal_voltage(Ex, x, y, on)
    force(Ex = zeros(5), x = 0.0; on = g) =
        () -> yee_longitudinal_field(Ex, x, on; shape = cloud)
    few = new[1:5]
    broken = [0, NaN, 0, 0, 0]
    shared = YeeChargeWorkspace{Float64}(5, 3.3, rho, zeros(6))
    check_inputs(
        "closed PEC grid" => () -> YeeChargeWorkspace(ring),
        "one spatial dimension" => () -> YeeChargeWorkspace(plane),
        "one spatial dimension" => deposit(; grid = plane),
        "one spatial dimension" =>
            () -> yee_longitudinal_impulse!(flux, ps, old, new, plane, work),
        "one spatial dimension" => voltage(; on = plane),
        "one spatial dimension" => force(; on = plane),
        "closed PEC grid" => deposit(; grid = ring),
        "closed PEC grid" => voltage(; on = ring),
        "CIC() or YeeTriangularCloud" => deposit(; shape = TSC()),
        "ParticleSet, tuple or vector" => () -> yee_particle_charge!(rho, 1, g, work),
        "one-dimensional at grid precision" =>
            () -> yee_particle_charge!(rho, (particles(Float32)[1],), g, work),
        "workspace must match grid precision" =>
            deposit(; store = YeeChargeWorkspace(line(Float32))),
        "grid cell count and length" =>
            deposit(; store = YeeChargeWorkspace(YeeGrid((5,), (3.0,)))),
        "ordinary Vector" => deposit(; out = view(rho, :)),
        "output has the wrong length" => deposit(; out = zeros(5)),
        "must be independent" => deposit(; store = shared),
        "must not alias particle storage" =>
            () -> yee_particle_charge!(ps.weight, ps, g, work),
        "charge q must be finite" => deposit(s -> s.q = Inf),
        "weight[2] must be finite and nonnegative" => deposit(s -> s.weight[2] = -1),
        "current position[3] must be finite" => deposit(s -> s.x[1][3] = 3.4),
        "old position[1] must be finite" => path(; before = old .- 1),
        "new position[6] must be finite" => path(; after = [new[1:5]; NaN]),
        "must be tuples or one-based vectors" => path(; species = (ps,), before = 1),
        "one old/new position vector" => path(; species = (ps,), before = (), after = (new,)),
        "vectors of grid precision" => path(; before = Float32.(old)),
        "endpoint count must equal" => path(; after = new[1:5]),
        "must not alias endpoint storage" => path(; out = few, after = view(few, [1:5; 5])),
        "entries" => voltage(zeros(4)),
        "strided vector of grid precision" => voltage(zeros(Float32, 5)),
        "endpoints must have grid precision" => voltage(zeros(5), 0.0f0),
        "new position[1] must be finite" => voltage(zeros(5), 0.0, 4.0),
        "path voltage field must be finite" => voltage(broken),
        "coordinate must have grid precision" => force(zeros(5), 0.0f0),
        "current position[1] must be finite" => force(zeros(5), -1.0),
        "cloud field must be finite" => force(broken),
    )
end
