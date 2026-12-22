# Electrons and optional ions with the complete Maxwell equations on a periodic grid.
using HybridPlasmaPIC, Random, Serialization, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
# The model and whether its ions move.
const CASES = [(Model, mobile) for Model in (EMPIC1D, EMPIC) for mobile in (false, true)]

# The planar model stores only the components of a wave along x with E along y.
electric(es::EMPIC) = es.E
electric(es::EMPIC1D) = (es.Ex, es.Ey, zero(es.Ex))
magnetic(es::EMPIC) = es.B
magnetic(es::EMPIC1D) = (zero(es.Bz), zero(es.Bz), es.Bz)
at(vectors, p) = map(v -> v[p], vectors)
cross(a, b) = ntuple(3) do c
    i, j = mod1(c + 1, 3), mod1(c + 2, 3)
    return a[i] * b[j] - a[j] * b[i]
end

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
    g = FourierGrid(n, Float64.(n))
    species = map(((-1, 1), (1, mi))[1:(1+mobile)]) do (q, m)
        ps = ParticleSet{length(n),Float64}(prod(n); q, m)
        load_lattice!(ps, zero.(g.L), g.L, n)
        set_density_weight!(ps, 1, g)
    end
    es = Model(g, prod(n); c, mi, mobile, n_sub)
    k = ((2pi ./ n)..., 0, 0)[1:3]
    # Linear polarization in one dimension, circular in two.
    e = Model === EMPIC1D ? (0, 1, 0) : (-k[2], k[1], -im * hypot(k...)) ./ hypot(k...)
    S = prod(cos.(k ./ 2))
    s = h / 2 * sqrt(c^2 * sum(abs2, k) + S^2 * (1 + mobile / mi))
    b = h / (2 * s) .* cross(k, e)
    u(ps) = im * h * ps.q * S / (2 * s * ps.m) .* e
    wave(amplitude, x, angle) = a * real(amplitude * cis(sum(k[1:length(x)] .* x) - angle))
    for d = 1:3
        for I in CartesianIndices(n)
            electric(es)[d][I] = wave(e[d], Tuple(I) .- 1, 0)
            magnetic(es)[d][I] = wave(b[d] * sqrt(1 - s^2), Tuple(I) .- 1, 0)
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
            x = Tuple(I) .- 1
            defect = max(defect, abs(electric(es)[d][I] - wave(e[d], x, angle)))
            defect = max(defect, abs(magnetic(es)[d][I] - wave(b[d], x, angle - asin(s))))
        end
        for ps in species, p in eachindex(ps.weight)
            expected = wave(u(ps)[d], at(ps.x, p), angle - asin(s))
            defect = max(defect, abs(ps.v[d][p] - expected))
        end
    end
    @test defect <= 64eps() * a
    # The square of a cosine is 1/2 on average.
    energy = prod(n) * a^2 / 4 * (sum(abs2, e) + c^2 * sum(abs2, b))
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

# On four cells the central difference, scaled by pi/L, is the exact derivative of every
# mode. The only part that it cannot see is the mean over the cells of equal parity.
function slope(f, d, g)
    d <= ndims(f) || return zero(f)
    shift = ntuple(j -> Int(j == d), ndims(f))
    return pi / g.L[d] .* (circshift(f, .-shift) .- circshift(f, shift))
end
curl(F, g) = ntuple(3) do c
    i, j = mod1(c + 1, 3), mod1(c + 2, 3)
    return slope(F[j], i, g) .- slope(F[i], j, g)
end
function hidden(f)
    shifts = CartesianIndices(map(_ -> 0:1, size(f)))
    return sum(shift -> circshift(f, 2 .* Tuple(shift)), shifts) ./ length(shifts)
end
largest(parts) = maximum(part -> maximum(abs, part), parts)

# The divergence, the curl and the hidden part determine a field.
function deviation(F, density, rotation, unseen, g)
    divergence = sum(d -> slope(F[d], d, g), 1:length(g.n))
    gauss = divergence .- density .+ hidden(density)
    return largest((gauss, (curl(F, g) .- rotation)..., (hidden.(F) .- unseen)...))
end

function scattered(rng, g::FourierGrid{D}, mi; counts = (7, 5)) where {D}
    return map(((-1, 1, counts[1]), (1, mi, counts[2]))) do (q, m, count)
        ps = ParticleSet{D,Float64}(count; q, m)
        foreach((x, L) -> x .= L .* rand(rng, count), ps.x, g.L)
        foreach(v -> randn!(rng, v), ps.v)
        D == 1 && fill!(ps.v[3], 0)
        rand!(rng, ps.weight)
        return ps
    end
end
grid(Model) = Model === EMPIC1D ? FourierGrid((4,), (2.0,)) : FourierGrid((4, 4), (2.0, 3.0))

@testset "One step of scattered particles satisfies the discrete equations $case" for case in CASES
    Model, mobile = case
    # The curl of the new field reaches about 100, so this allows for some 40 roundings.
    rng, h, c, mi, tolerance = Xoshiro(0x21), 1 / 8, 2.0, 4.0, 4096eps()
    g = grid(Model)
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
    E, B, start = map(copy, electric(es)), map(copy, magnetic(es)), deepcopy(species)
    @test deviation(E, charge(), curl(seed, g), hidden.(seed), g) <= tolerance
    step_empic!(es, species..., h)

    current, defect = ntuple(_ -> zeros(g.n), 3), 0.0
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
        foreach((J, u) -> deposit!(J, ps.q * ps.weight[p] * u, middle, g), current, v)
    end
    @test defect <= tolerance

    half = B .- h / 2 .* curl(E, g)
    @test largest(magnetic(es) .- half) <= tolerance
    rotation = curl(E .+ h .* (c^2 .* curl(half, g) .- current), g)
    unseen = map((f, J) -> hidden(f) .- h * sum(J) / length(J), E, current)
    @test deviation(electric(es), charge(), rotation, unseen, g) <= tolerance
    @test largest((es.rho_np1 .- charge(),)) <= tolerance

    @test charge_conservation_residual(es, h) <= tolerance
    # Twice the current removes the change of the charge once too often.
    foreach(J -> J .*= 2, Model === EMPIC1D ? (es.Jx,) : es.J)
    @test charge_conservation_residual(es, h) ≈ 1 rtol = tolerance
end

# In units of the length 2^-a and the time 2^-b every number only changes its exponent. The
# extreme units leave the range in which the ordinary transforms and products are safe.
const UNITS = [(-507, -507, 2), (507, 507, 2), (510, 0, 16), (-510, 0, 1 / 4), (1022, 515, 2)]
current(es::EMPIC) = es.J
current(es::EMPIC1D) = (es.Jx, es.Jy)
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
        rng, usual, relativistic = Xoshiro(7), grid(Model), c == 16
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
        rng, g = Xoshiro(9), grid(Model)
        species = scattered(rng, g, 4.0)[1:(1+mobile)]
        es = Model(g, 1; c = 2.0^40, mi = 4.0, mobile, relativistic)
        foreach(f -> randn!(rng, f), (electric(es)..., magnetic(es)...))
        init_empic!(es, species...)
        step_empic!(es, species..., 1 / 8)
        return map(last, quantities(es, species, 0, 0))
    end
    @test all(largest(x .- y) <= 64eps() * largest(y) for (x, y) in zip(relativistic, classical))
end

@testset "The kick without range checks agrees with the checked one" begin
    rng, factor = Xoshiro(4), H._validated_boris_factor(ParticleSet{1,Float64}(1; q = -1))
    arguments = (0.5, -0.25, 1.0, randn(rng, 6)..., factor, 1 / 8, 2.0)
    fast, checked = H._boris_rel_native(arguments...), H._boris_rel(arguments...)
    @test maximum(abs, fast .- checked) <= 16eps()
    strong = (0.0, 0.0, 0.0, 2.0^40, zeros(5)..., factor, 1.0, 1.0)
    @test_throws "subluminal velocity domain" H._boris_rel_native(strong...)
end

@testset "Restart, rejected steps and invalid input" begin
    function fresh(Model; mobile = true, seed = 1, counts = (6, 6), options...)
        g = grid(Model)
        species = scattered(Xoshiro(seed), g, 4; counts)[1:(1+mobile)]
        es = Model(g, 1; mi = 4, mobile, c = 16, relativistic = true, n_sub = 2, options...)
        randn!(Xoshiro(seed), magnetic(es)[3])
        return init_empic!(es, species...), species...
    end
    change(; values...) = state -> merge(state, values)
    damages = [
        "missing required fields" => state -> Base.structdiff(state, (; mi = 0)),
        "collection destination" => change(; particle_layout = :collection),
        "checkpoint integrator" => change(; integrator = :empic),
        "shape type" => change(; shape = TSC()),
        "mi type" => change(; mi = 4.0f0),
        "n0 must be" => change(; n0 = -1.0),
        "c must be" => change(; c = 0.0),
        "mi must be" => change(; mi = Inf),
        "relativistic must be a Bool" => change(; relativistic = 1),
        "mobile must be a Bool" => change(; mobile = 1),
        "ion mobility does not match" => change(; mobile = false),
        "n_sub must be a positive Int" => change(; n_sub = 0),
        "last_sub_dt type" => change(; last_sub_dt = 0.125f0),
        "between zero and last_dt" => change(; last_sub_dt = 1.0),
        "zero before stepping and positive afterward" => change(; last_sub_dt = 0.0),
        "inconsistent with its completed clock" => change(; time = 1 / 16),
        "with q = -1" => state -> merge(state, (; electrons = state.ions)),
        "checkpoint electrons: particle" => state -> (state.electrons.v[1][1] = 16; state),
        "requires ion particles" => change(; ions = nothing),
        "must equal the EMPIC constructor" => change(; mi = 5.0),
        "checkpoint ions: particle" => state -> (state.ions.v[1][1] = 16; state),
        "ion storage must be independent" =>
            state -> merge(state, (; ions = merge(state.ions, (; x = state.electrons.x)))),
    ]
    mktempdir() do directory
        raw, archive, damaged = joinpath.(directory, ("raw", "archive", "damaged"))
        load_raw!(run) = load_checkpoint!(run..., raw)
        load_archived!(run) = H._restore_checkpoint_state!(run..., load_archive(archive).state)
        @testset "$Model $mobile" for (Model, mobile) in CASES
            original = fresh(Model; mobile)
            step_empic!(original..., 1 / 4)
            saved = saved_state(original...)
            save_checkpoint(raw, original...)
            archive_run(archive, original...; rng_seed = 1)
            step_empic!(original..., 1 / 8)
            next = saved_state(original...)
            for restore! in (load_raw!, load_archived!)
                other = (; n0 = 3, c = 8, relativistic = false, n_sub = 1)
                restored = fresh(Model; mobile, seed = 2, counts = (4, 9), other...)
                restore!(restored)
                @test isempty(differences(saved_state(restored...), saved))
                step_empic!(restored..., 1 / 8)
                @test isempty(differences(saved_state(restored...), next))
            end
            step_empic!(original..., 0)
            @test isempty(differences(saved_state(original...), next))
        end

        es, electrons, ions = fresh(EMPIC1D)
        step_empic!(es, electrons, ions, 1 / 4)
        save_checkpoint(raw, es, electrons, ions)
        for (message, damage) in damages
            serialize(damaged, damage(deserialize(raw)))
            check_rejected(message, es, electrons, ions) do
                load_checkpoint!(es, electrons, ions, damaged)
            end
        end
        plane = ParticleSet{2,Float64}(6; q = -1)
        still, mobile_state = first(fresh(EMPIC1D; mobile = false)), joinpath(directory, "mobile")
        cp(raw, mobile_state)
        save_checkpoint(raw, still, electrons)
        serialize(damaged, merge(deserialize(raw), (; ions = deserialize(raw).electrons)))
        check_inputs(
            "electrons do not match" => () -> load_checkpoint!(es, plane, ions, mobile_state),
            "requires destination ions" => () -> load_checkpoint!(es, electrons, mobile_state),
            "requires destination ions" =>
                () -> load_checkpoint!(es, electrons, plane, mobile_state),
            "must be independent" => () -> load_checkpoint!(es, ions, ions, mobile_state),
            "does not restore ion" => () -> load_checkpoint!(still, electrons, ions, raw),
            "cannot contain ion" => () -> load_checkpoint!(still, electrons, damaged),
        )
    end

    for Model in (EMPIC1D, EMPIC)
        # The electrons have already moved when the light ions reach the speed of light.
        es, electrons, ions = light = fresh(Model)
        step_empic!(light..., 1 / 4)
        es.mi = ions.m = 1e-300
        fill!(electric(es)[1], 1)
        check_rejected(() -> step_empic!(light..., 1 / 4), "subluminal velocity domain", light...)

        es, electrons, ions = fresh(Model)
        function particles(; speed = 0, options...)
            ps = ParticleSet{length(es.g.n),Float64}(6; options...)
            foreach(x -> fill!(x, 0), ps.x)
            fill!(ps.v[2], speed)
            return ps
        end
        function with(; last_dt = 0, options...)
            model = Model(es.g, 6; mi = 4, mobile = true, c = 16, relativistic = true, options...)
            model.last_dt[] = last_dt
            return model
        end
        start(e, i = nothing) = () -> init_empic!(with(), e, i)
        advance(dt; e = electrons, i = ions, m = es) = () -> step_empic!(m, e, i, dt)
        halted, minced = with(), with(; n_sub = typemax(Int))
        halted.n_sub = 0
        check_inputs(
            "n_sub must be" => () -> with(; n_sub = 0),
            "n0 must be" => () -> with(; n0 = -1),
            "c must be" => () -> with(; c = 0),
            "mi must be" => () -> with(; mi = Inf),
            "requires an ion ParticleSet in init_empic!" => start(electrons),
            "with q = -1" => start(ions, ions),
            "with m = 1" => start(particles(; q = -1, m = 2), ions),
            "with q = 1" => start(electrons, electrons),
            "must equal the EMPIC constructor" => start(electrons, particles(; m = 5)),
            "init_empic!: particle" => start(particles(; speed = 16, q = -1), ions),
            "init_empic! ion species" => start(electrons, particles(; speed = 16, m = 4)),
            "requires an ion ParticleSet in step_empic!" => advance(1; i = nothing),
            "with q = -1" => advance(1; e = ions),
            "must equal the EMPIC constructor" => advance(1; i = particles(; m = 5)),
            "step_empic!: particle" => advance(1; e = particles(; speed = 16, q = -1)),
            "step_empic! ion species" => advance(1; i = particles(; speed = 16, m = 4)),
            "requires finite dt" => advance(Inf),
            "requires nonnegative dt" => advance(-1),
            "step_empic! requires dt = 0 or" => advance(floatmin()),
            "substep dt/n_sub requires dt = 0 or" => advance(2floatmin()),
            "must be representable and positive" => advance(2floatmin(); m = minced),
            "n_sub must be" => advance(1; m = halted),
            "inconsistent with its phase" => advance(1; m = with(; last_dt = 1)),
        )
    end
    space = FourierGrid((2, 2, 2, 2), (1.0, 1.0, 1.0, 1.0))
    check_inputs("supports D = 1, 2, or 3" => () -> EMPIC(space, 1))
end
