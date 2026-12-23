# Electrons and optional ions with the complete Maxwell equations on a periodic grid.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/four_cells.jl")
# The model and whether its ions move.
const CASES = [(Model, mobile) for Model in (EMPIC1D, EMPIC) for mobile in (false, true)]
at(vectors, p) = map(v -> v[p], vectors)

# The wave E ~ exp(i*(k*x - w*t)) moves cold particles at the cell centres by less than one
# unit in the last place. A gather or a deposit there multiplies it by S = prod(cos(k*dx/2)).
# Leapfrog steps of length h give with s = sin(w*h/2)
#
#     s^2 = (h/2)^2 * (c^2*k^2 + S^2*sum(n*q^2/m)),    B = h*(k x E)/(2s),    v = i*h*q*S*E/(2s*m).
#
# B and v belong to half steps. The mean of two neighbours is cos(w*h/2) times as large.
@testset "A light wave follows its discrete dispersion relation $case" for case in CASES
    (Model, mobile), h, c, mi, a = case, 1 / 4, 2.0, 4.0, 2.0^-60
    n, n_sub = Model === EMPIC1D ? (8,) : (4, 8), 2 - mobile
    g = FourierGrid(n, n .* (2.0, 1.5)[1:length(n)])
    species = map(((-1, 1), (1, mi))[1:(1+mobile)]) do (q, m)
        ps = ParticleSet{length(n),Float64}(prod(n); q, m)
        load_lattice!(ps, zero.(g.L), g.L, n)
        set_density_weight!(ps, 1, g)
    end
    es = Model(g, prod(n); c, mi, mobile, n_sub)
    k = ((2pi ./ g.L)..., 0, 0)[1:3]
    # Linear polarization in one dimension, circular in two.
    e = Model === EMPIC1D ? (0, 1, 0) : (-k[2], k[1], -im * hypot(k...)) ./ hypot(k...)
    S = prod(cos.(k[1:length(n)] .* g.dx ./ 2))
    s = h / 2 * sqrt(c^2 * sum(abs2, k) + S^2 * (1 + mobile / mi))
    b = h / (2 * s) .* cross(k, e)
    u(ps) = im * h * ps.q * S / (2 * s * ps.m) .* e
    wave(amplitude, x, angle) = a * real(amplitude * cis(sum(k[1:length(x)] .* x) - angle))
    place(I) = (Tuple(I) .- 1) .* g.dx
    for d = 1:3
        for I in CartesianIndices(n)
            electric(es)[d][I] = wave(e[d], place(I), 0)
            magnetic(es)[d][I] = wave(b[d] * sqrt(1 - s^2), place(I), 0)
        end
        for ps in species, p in eachindex(ps.weight)
            ps.v[d][p] = wave(u(ps)[d] * sqrt(1 - s^2), at(ps.x, p), 0)
        end
    end
    init_empic!(es, species...)
    foreach(_ -> step_empic!(es, species..., n_sub * h), 1:2)
    clock = (es.time[], es.step[], es.last_dt[], es.last_sub_dt[])
    @test clock == (2 * n_sub * h, 2, n_sub * h, h)
    angle, defect = 4 * n_sub * asin(s), 0.0
    for d = 1:3
        for I in CartesianIndices(n)
            defect = max(defect, abs(electric(es)[d][I] - wave(e[d], place(I), angle)))
            expected = wave(b[d], place(I), angle - asin(s))
            defect = max(defect, abs(magnetic(es)[d][I] - expected))
        end
        for ps in species, p in eachindex(ps.weight)
            expected = wave(u(ps)[d], at(ps.x, p), angle - asin(s))
            defect = max(defect, abs(ps.v[d][p] - expected))
        end
    end
    @test defect <= 64eps() * a
    # The square of a cosine is 1/2 on average.
    energy = prod(g.L) * a^2 / 4 * (sum(abs2, e) + c^2 * sum(abs2, b))
    @test em_field_energy(es) ≈ energy rtol = 64eps()
end

# Linear weighting, written out: the nodes around a position and their weights.
function nodes(x, g)
    s = x ./ g.dx
    return map(vec(CartesianIndices(map(_ -> 0:1, x)))) do corner
        node = floor.(Int, s) .+ Tuple(corner)
        CartesianIndex(mod1.(node .+ 1, g.n)) => prod(1 .- abs.(s .- node))
    end
end
gather(F, x, g) = map(f -> sum(weight * f[I] for (I, weight) in nodes(x, g)), F)
function deposit!(density, amount, x, g)
    for (I, weight) in nodes(x, g)
        density[I] += amount * weight / prod(g.dx)
    end
    return density
end

# The divergence, the curl and the hidden part determine a field.
function deviation(F, density, rotation, unseen, g)
    divergence = sum(d -> slope(F[d], d, g), 1:length(g.n))
    gauss = divergence .- density .+ hidden(density)
    return largest((gauss, (curl(F, g) .- rotation)..., (hidden.(F) .- unseen)...))
end

@testset "One step of scattered particles satisfies the discrete equations $case" for case in CASES
    Model, mobile = case
    # The curl of the new field reaches about 100, so this allows for some 40 roundings.
    rng, h, c, mi, tolerance = Xoshiro(0x21), 1 / 8, 2.0, 4.0, 4096eps()
    g = cells(Model)
    species = scattered(rng, g, mi)[1:(1+mobile)]
    es = Model(g, 1; n0 = 2, c, mi, mobile)
    foreach(f -> randn!(rng, f), (electric(es)..., magnetic(es)...))
    Model === EMPIC1D && fill!(es.Ex, 0)
    function charge()
        density = fill(mobile ? 0.0 : 2.0, g.n)
        for ps in species, p in eachindex(ps.weight)
            deposit!(density, ps.q * ps.weight[p], at(ps.x, p), g)
        end
        return density
    end
    seed = map(copy, electric(es))
    init_empic!(es, species...)
    # A population may grow between two steps. Two halves of a particle act like the whole one.
    for ps in species
        ps.weight ./= 2
        append_particles!(ps, ps)
    end
    E, B, start = map(copy, electric(es)), map(copy, magnetic(es)), deepcopy(species)
    @test deviation(E, charge(), curl(seed, g), hidden.(seed), g) <= tolerance
    step_empic!(es, species..., h)

    J, defect = ntuple(_ -> zeros(g.n), 3), 0.0
    for (ps, old) in zip(species, start), p in eachindex(ps.weight)
        x, v, push = at(old.x, p), at(ps.v, p), h * ps.q / ps.m
        e, b = gather(E, x, g), gather(B, x, g)
        # The loaded velocity belongs to the time of E, half a step after the kick begins.
        opening = at(old.v, p) .- push / 2 .* (e .+ cross(at(old.v, p), b))
        kick = v .- opening .- push .* (e .+ cross((v .+ opening) ./ 2, b))
        move = h .* v[1:length(x)]
        drift = rem.(at(ps.x, p) .- x .- move, g.L, RoundNearest)
        defect = max(defect, maximum(abs, kick), maximum(abs, drift))
        middle = mod.(x .+ move ./ 2, g.L)
        foreach((j, u) -> deposit!(j, ps.q * ps.weight[p] * u, middle, g), J, v)
    end
    @test defect <= tolerance

    half = B .- h / 2 .* curl(E, g)
    @test largest(magnetic(es) .- half) <= tolerance
    rotation = curl(E .+ h .* (c^2 .* curl(half, g) .- J), g)
    unseen = map((f, j) -> hidden(f) .- h * sum(j) / length(j), E, J)
    @test deviation(electric(es), charge(), rotation, unseen, g) <= tolerance
    @test largest((es.rho_np1 .- charge(),)) <= tolerance

    @test charge_conservation_residual(es, h) <= tolerance
    # Twice the current removes the change of the charge once too often.
    foreach(j -> j .*= 2, current(es))
    @test charge_conservation_residual(es, h) ≈ 1 rtol = tolerance

    # Then B moves from the middle of this step to the middle of a step with half the length.
    E, B = map(copy, electric(es)), map(copy, magnetic(es))
    step_empic!(es, species..., h / 2)
    @test largest(magnetic(es) .- (B .- 3h / 4 .* curl(E, g))) <= tolerance
end

# In units of the length 2^-a and the time 2^-b every number only changes its exponent. The
# extreme units leave the range in which the ordinary transforms and products are safe.
const UNITS = [(-507, -507, 2), (507, 507, 2), (510, 0, 16), (-510, 0, 1 / 4), (1022, 515, 2)]
quantities(es, species, a, b) = [
    a => [x for ps in species for x in ps.x],
    a - b => [v for ps in species for v in ps.v],
    length(es.g.n) * a - 2b => [ps.weight for ps in species],
    a - 2b => electric(es),
    -b => magnetic(es),
    a - 3b => current(es),
    -2b => (es.rho_n, es.rho_np1),
]
function convert!(quantities, direction)
    for (exponent, parts) in quantities, part in parts
        part .= ldexp.(part, direction * exponent)
    end
    return map(last, quantities)
end

@testset "Extreme units of length and time change only the exponents $case" for case in CASES
    Model, mobile = case
    function run(a, b, c)
        rng, usual, relativistic = Xoshiro(7), cells(Model), c == 16
        species = scattered(rng, usual, 4.0)[1:(1+mobile)]
        g, n0 = FourierGrid(usual.n, ldexp.(usual.L, a)), ldexp(2.0, -2b)
        options = (; n0, c = ldexp(Float64(c), a - b), mi = 4.0, mobile, relativistic)
        es = Model(g, 1; n_sub = 2, options...)
        foreach(f -> randn!(rng, f), (electric(es)..., magnetic(es)...))
        convert!(quantities(es, species, a, b), 1)
        init_empic!(es, species...)
        foreach(_ -> step_empic!(es, species..., ldexp(1 / 8, b)), 1:2)
        residual = charge_conservation_residual(es, ldexp(1 / 16, b))
        return residual, convert!(quantities(es, species, a, b), -1)
    end
    # The weights in the plane have no units in which only the fields are this small.
    for (a, b, c) in (Model === EMPIC1D ? [UNITS; (-1010, 5, 2)] : UNITS)
        (residual, extreme), (_, usual) = run(a, b, c), run(0, 0, c)
        @test residual <= 1e-12
        @test all(largest(x .- y) <= 1e-12 * largest(y) for (x, y) in zip(extreme, usual))
    end
end

@testset "Far below the speed of light the particles move classically $case" for case in CASES
    Model, mobile = case
    relativistic, classical = map((true, false)) do relativistic
        rng, g = Xoshiro(9), cells(Model)
        species = scattered(rng, g, 4.0)[1:(1+mobile)]
        es = Model(g, 1; c = 2.0^40, mi = 4.0, mobile, relativistic)
        foreach(f -> randn!(rng, f), (electric(es)..., magnetic(es)...))
        init_empic!(es, species...)
        step_empic!(es, species..., 1 / 8)
        return map(last, quantities(es, species, 0, 0))
    end
    @test all(largest(x .- y) <= 64eps() * largest(y) for (x, y) in zip(relativistic, classical))
end
