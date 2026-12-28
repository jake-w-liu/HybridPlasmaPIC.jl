# Electromagnetic collections whose particles and fields advance together in intervals that an
# embedded error estimate chooses.
using HybridPlasmaPIC, LinearAlgebra, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false
include("support/coupled_empic.jl")

@testset "Coupled displacements wrap only after the mean drift, $T" for T in (Float32, Float64)
    width, h = one(T), T(1 / 8)
    half = nextfloat(zero(T))
    for (x, steps, speeds) in (
        (zero(T), h, (-one(T),)),
        (prevfloat(width), h, (one(T), one(T))),
        (T(7 / 8), h, (one(T),)),
        (T(1 / 2), h, (one(T), nextfloat(-one(T)))),
        (zero(T), half, (T(2), zero(T))),
    )
        target = Q(x) + Q(steps) * sum(Q, speeds) / length(speeds)
        wanted = H._periodic_represented_lift(target, width)
        found = H._ec_place(x, speeds, steps, width, :high, 1, 1)
        @test found === (wanted.wrapped, Int(wanted.winding))
    end
    for v in (T(2), -T(2), floatmax(T))
        @test_throws H._EMPICCoupledReject H._ec_place(zero(T), (v,), h, width, :low, 1, 1)
    end
    @test H._ec_largest_shift(T[0, 7/8], [0, 0], T[1/8, 1/16], [0, 1], width) == 3 // 16
end

@testset "Rounding onto the quarter-period travel limit, $T" for T in (Float32, Float64)
    u, h = nextfloat(zero(T)), T(1 / 8)
    # Three quarters of the smallest spacing round to one spacing, exactly
    # a quarter of this box. Half the step keeps the original coordinate.
    for (x, speeds) in ((u, (6u,)), (2u, (-6u, -6u)))
        @test_throws H._EMPICCoupledReject H._ec_place(x, speeds, h, 4u, :low, 1, 1)
        @test H._ec_place(x, speeds, h / 2, 4u, :low, 1, 1) === (x, 0)
    end
    m = floatmin(T)
    place(v, L) = H._ec_place(zero(T), (v,), h, L, :low, 1, 1)
    @test_throws H._EMPICCoupledReject place(prevfloat(2m), m)
    @test place(2m, nextfloat(m)) === (m / 4, 0)

    # A single cell has no nonzero wave number, so this period is supported.
    grid = FourierGrid((1,), (4u,))
    ps = ParticleSet{1,T}(1)
    ps.x[1][1], ps.v[1][1], ps.weight[1] = u, 6u, 0
    species = [ps]
    es = EMPIC1D(grid, species; species_dt = T[1], event_budget = 8, error_control = CONTROL)
    step_empic!(init_empic!(es, species), species, h)
    call = electromagnetic_diagnostics(es, species).last_error_control_report
    @test only(call.rejections).reason === :travel
    @test only(call.rejections).defect == 1
    @test [row.dt for row in call.intervals] == [h / 2, h / 2]
    @test only(ps.x[1]) == u
    @test all(row -> only(row.lifts.high[1].defect[1]) == -3Q(u) / 8, call.intervals)
end

# The same pair of Euler's and Heun's method with dense matrices for the interpolation and the
# Fourier transform. Unresolved modes have the wave vector zero.
spline(::CIC, r) = max(0, 1 - r)
spline(::TSC, r) = r <= 1 / 2 ? 3 / 4 - r^2 : max(0, 3 / 2 - r)^2 / 2
spline(::PCS, r) = r <= 1 ? 2 / 3 - r^2 + r^3 / 2 : max(0, 2 - r)^3 / 6
function lattice(n, L)
    index = [I[d] - 1 for I in vec(CartesianIndices(n)), d in eachindex(n)]
    wave(m, d) = 2m == n[d] ? 0.0 : 2pi / L[d] * (2m < n[d] ? m : m - n[d])
    k = [d <= length(n) ? wave(index[m, d], d) : 0.0 for m in axes(index, 1), d = 1:3]
    F = [cispi(-2 * sum(a .* b ./ n)) for a in eachrow(index), b in eachrow(index)]
    return (; n, L, index, k, F)
end
back(g, modes) = real.(g.F' * modes) ./ prod(g.n)
function curl(g, X)
    modes = g.F * X
    return back(g, stack(m -> im .* cross(g.k[m, :], modes[m, :]), axes(modes, 1); dims = 1))
end
# Change the part of X along k until i*k*X = s. Unresolved modes other than the mean can go.
function along_k(g, X, s; keep = false)
    modes, wanted = g.F * X, g.F * s
    for m in axes(modes, 1)
        k = g.k[m, :]
        if iszero(k)
            m == 1 || keep || (modes[m, :] .= 0)
        else
            modes[m, :] .+= k .* (-im * wanted[m] - sum(k .* modes[m, :])) ./ sum(abs2, k)
        end
    end
    return back(g, modes)
end

function markers(species)
    join(f) = reduce(vcat, map(f, species))
    number(ps) = length(ps.weight)
    x, v = join(ps -> Float64.(stack(ps.x))), join(ps -> Float64.(stack(ps.v)))
    ratio = join(ps -> fill(Float64(ps.q) / Float64(ps.m), number(ps)))
    charge = join(ps -> Float64(ps.q) .* Float64.(ps.weight))
    return (; x, v, ratio, charge, population = reduce(vcat, map(fill, 1:4, number.(species))))
end

# What the particles contribute at one time: force, charge density, current density and power.
function stage(g, shape, light, p, x, v, E, B)
    dx, D = g.L ./ g.n, length(g.n)
    near(i, cell, d) =
        sum(-1:1) do image
            spline(shape, abs(x[i, d] / dx[d] - g.index[cell, d] + image * g.n[d]))
        end
    W = [prod(d -> near(i, cell, d), 1:D) for i in axes(x, 1), cell in axes(g.index, 1)]
    e, b = W * E, W * B
    force = stack(axes(v, 1); dims = 1) do i
        u, F = v[i, :], e[i, :] + cross(v[i, :], b[i, :])
        s = 1 - dot(u, u) / light^2
        MOBILE[p.population[i]] * p.ratio[i] * sqrt(s) * (F - u * dot(u, e[i, :]) / light^2)
    end
    density, flux = W' * p.charge ./ prod(dx), W' * (p.charge .* v) ./ prod(dx)
    return (; force, density, flux, power = sum(p.charge .* v .* e))
end

function euler_heun(g, shape, light, p, E, B, h)
    speed = isinf(light) ? 2.0 : light # The limit of low speed keeps the speed of light 2.
    at(state...) = stage(g, shape, light, p, state...)
    s0, turn = at(p.x, p.v, E, B), curl(g, B)
    function finish(x, v, flux, turnE, turnB)
        rho = at(x, v, E, B).density
        J = along_k(g, flux, (s0.density .- rho) ./ h)
        return (; x, v, E = E .+ h .* (speed^2 .* turnB .- J), B = B .- h .* turnE, J, rho)
    end
    low = finish(p.x .+ h .* p.v[:, axes(p.x, 2)], p.v .+ h .* s0.force, s0.flux, curl(g, E), turn)
    s1 = at(low.x, low.v, low.E, low.B)
    mean(a, b) = (a .+ b) ./ 2
    high = finish(
        p.x .+ h .* mean(p.v, low.v)[:, axes(p.x, 2)],
        p.v .+ h .* mean(s0.force, s1.force),
        mean(s0.flux, s1.flux),
        curl(g, mean(E, low.E)),
        mean(turn, curl(g, low.B)),
    )
    return (; low, high, work = h * mean(s0.power, s1.power))
end

# The largest difference of each quantity in units of the rounding error.
function errors(record, wanted, L, T)
    p = markers(record.species)
    x, period = p.x .- wanted.x, collect(L)'
    x .-= period .* round.(x ./ period)
    others = (electric(record.fields), magnetic(record.fields), current(record.fields))
    found = (; x, v = p.v .- wanted.v, E = others[1] .- wanted.E, B = others[2] .- wanted.B)
    return map(a -> maximum(abs, a) / eps(T), (; found..., J = others[3] .- wanted.J))
end

# The largest difference of the two results in units of the allowed error.
function norms(settings, p, L, start, low, high)
    rows(values) = values isa Tuple ? [Float64(values[s]) for s in p.population] : values
    scale(role, size) = rows(settings.atol[role]) .+ rows(settings.rtol[role]) .* size
    function compare(role)
        size = max.(abs.(start[role]), abs.(low[role]), abs.(high[role]))
        return maximum(abs.(high[role] .- low[role]) ./ scale(role, size))
    end
    x = maximum((abs.(high.x .- low.x)./scale(:x, L'))[MOBILE[p.population], :])
    return (; x, v = compare(:v), E = compare(:E), B = compare(:B))
end

function energies(species, E, B, light, volume)
    field = volume * (sum(abs2, Q.(E)) + Q(light)^2 * sum(abs2, Q.(B))) / 2
    square(ps) = sum(v -> sum(Q.(ps.weight) .* Q.(v) .^ 2), ps.v)
    return field, sum(ps -> Q(ps.m) * square(ps) / 2, species)
end

const SCALES = (
    atol = allowed(; x = (1 / 2, 1 / 4, 1, 1), v = (1 / 4, 1 / 2, 1, 1)),
    rtol = (x = (1 / 8, 1 / 4, 0, 0), v = (0, 1 / 2, 0, 0), E = 1 / 4, B = 1 / 8, clock = 0),
)
const LINE, PLANE = ((4,), (2.0,)), ((4, 3), (2.0, 0.75))
const PAIRS = (
    (EMPIC1D, Float64, LINE, CIC(), false, SCALES),
    (EMPIC1D, Float64, LINE, CIC(), true, (; extended_spectral_range = true)),
    (EMPIC, Float64, PLANE, TSC(), false, SCALES),
    (EMPIC, Float64, PLANE, TSC(), true, (; extended_spectral_range = :integer_fft_v1)),
    (
        EMPIC1D,
        Float32,
        ((5,), (2.5,)),
        PCS(),
        false,
        (domain = :pcs_continuous_v1, extended_spectral_range = :integer_fft_v1),
    ),
)

@testset "One interval of the coupled pair $case" for case in PAIRS
    Model, T, (n, L), shape, relativistic, options = case
    g, h, volume = lattice(n, L), 1 / 32, prod(L ./ n)
    species, settings = plasma(L, T), control(; options...)
    calendar = (; species_dt = [1, 1, 0, 1], event_budget = 8, error_control = settings)
    fixed = (; c = 2, mobile = MOBILE, shape, relativistic)
    es = Model(FourierGrid(n, T.(L)), species; fixed..., calendar...)
    seed(a, b) = [(mod(a * i + b * c, 7) - 3) / 16 for i in axes(g.index, 1), c = 1:3]
    E, B = seed(5, 3), [0.25 -0.125 0.5] .+ curl(g, seed(3, 2)) ./ 8
    set_fields!(es, E, B)
    init_empic!(es, species)
    p, light = markers(species), relativistic ? 2.0 : Inf
    # The start changes only the part of E that belongs to the charge.
    es isa EMPIC1D && (E[:, 3] .= 0; B[:, 1:2] .= 0)
    density = stage(g, shape, light, p, p.x, p.v, E, B).density
    @test electric(es) ≈ along_k(g, E, density; keep = true) atol = 256eps(T)
    @test magnetic(es) ≈ B atol = 256eps(T)

    E, B = electric(es), magnetic(es)
    before = energies(species, E, B, 2, volume)
    wanted = euler_heun(g, shape, light, p, E, B, h)
    step_empic!(es, species, h)
    report = electromagnetic_diagnostics(es, species)
    call = report.last_error_control_report
    interval = only(call.intervals)
    @test H._ec_report_cells(call) == call.costs.report_cells
    @test length(interval.stage0.stencil) == length(species)
    @test length(interval.stage1.forces[1].increments) == nparticles(first(species))
    # The two projections start with the same charge. Each must consume the
    # charge of its own endpoint, including modes invisible to the divergence.
    a, b = interval.low.fields, interval.high.fields
    @test a.rho_n == b.rho_n == es.rho_n
    @test vec(a.rho_n) ≈ density atol = 256eps(T)
    @test vec(a.rho_np1) ≈ wanted.low.rho atol = 256eps(T)
    @test vec(b.rho_np1) ≈ wanted.high.rho atol = 256eps(T)
    @test a.rho_np1 != b.rho_np1 && b.rho_np1 == es.rho_np1
    @test all(<=(256), errors(interval.low, wanted.low, L, T))
    @test all(<=(256), errors((; species, fields = es), wanted.high, L, T))
    found = NamedTuple{(:x, :v, :E, :B)}(interval.norms)
    mine = norms(settings, p, collect(L), (; p.v, E, B), wanted.low, wanted.high)
    @test all(<=(4096), map((a, b) -> abs(Float64(a) - b) / eps(T), found, mine))
    @test interval.norm == maximum(interval.norms)
    @test interval.lifts.high[1].winding[1] == [0, 1]
    @test (es.time[], es.step[], es.last_dt[], es.last_sub_dt[]) == (h, 1, h, h)
    # The field and the particles now have the same time.
    @test es isa EMPIC ? es.Bc == es.B : es.Bzc == es.Bz
    @test iszero(report.magnetic_time_offset) && all(iszero, report.velocity_time_offsets)

    # The ledger holds exact sums of the stored numbers.
    J, mean = current(es), Q.(E) .+ Q.(electric(es))
    used = Q(volume) * Q(h) * sum(Q.(J) .* mean) / 2
    @test call.work_used == used
    @test Float64(call.particle_work) ≈ wanted.work atol = 256eps(T)
    @test call.coupling_defect == call.particle_work - used
    relativistic && continue
    after = energies(species, electric(es), magnetic(es), 2, volume)
    @test call.field_defect == after[1] - before[1] + used
    @test call.particle_defect == after[2] - before[2] - call.particle_work
    @test report.physical_work_defect == call.total_defect == sum(after) - sum(before)
    @test report.reported_total_energy == sum(after) && iszero(report.accounting_defect)
end

@testset "Cells that a particle crosses" begin
    # From 7/4 to 9/4 in a box of length 2 with four cells. Each piece lists its first and last
    # cut, which TSC has in the middle of a cell.
    pieces(shape, a, b) = H._ec_cut_receipt(Q(a), Q(b), 2.0, 0.5, shape)
    for (shape, cuts) in ((CIC(), (4, 4, 0, 0)), (PCS(), (4, 4, 0, 0)), (TSC(), (3, 3, 0, 0)))
        found = pieces(shape, 7 / 4, 9 / 4)
        @test (found.direction, found.seam) == (1, true)
        left, right = found.segments
        @test (left.tile, left.start, left.finish) == (0, 7 // 4, 2)
        @test (right.tile, right.start, right.finish) == (1, 0, 1 // 4)
        @test (left.first, left.last, right.first, right.last) == cuts
    end
    found = pieces(CIC(), 9 / 8, 1 / 8)
    @test (found.direction, found.seam) == (-1, false)
    @test (only(found.segments).first, only(found.segments).last) == (1, 2)
    @test pieces(CIC(), 1, 1) == (direction = 0, seam = false, segments = ())
end

@testset "Estimator and exact transverse impulse at a support cut" begin
    # The alternating Ey has zero Fourier derivative. The tracer has no weight
    # and travels one cell per unit time. With z the offset in cells from
    # the cut, it samples 1-2|z| (CIC), -2z+2z|z| (TSC), or
    # 1/3-2z²+4|z|³/3 (PCS). Integrate each from -1/8 to 1/8.
    for (shape, impulse, euler, heun) in (
        (CIC(), 7 // 32, 3 // 16, 3 // 16),
        (TSC(), 0, 7 // 128, 0),
        (PCS(), 497 // 6144, 39 // 512, 39 // 512),
    )
        domain = shape isa PCS ? :pcs_continuous_v1 : :cic_tsc_continuous_v1
        tolerance = shape isa CIC ? 1 / 64 : 1.0
        settings = control(; domain, atol = allowed(; v = tolerance))
        es, ps = marker(; start = false, v = (1 / 2, 0, 0), shape, error_control = settings)
        ps[1].x[1][1] = shape isa TSC ? 3 / 16 : 4 - 1 / 16
        es.Ey .= repeat([1.0, -1.0], 4)
        init_empic!(es, ps)
        step_empic!(es, ps, 1 / 4)
        row = only(electromagnetic_diagnostics(es, ps).last_error_control_report.intervals)
        found = empic_error_effectivity(es, ps; refinements = 2)
        @test row.low.species[1].v[2][1] ≈ euler atol = 8eps()
        @test ps[1].v[2][1] ≈ heun atol = 8eps()
        @test Float64(found.references.extrapolated.v[1][2][1]) ≈ impulse atol = 8eps()
        truth = abs(heun - impulse) / tolerance
        @test Float64(found.extrapolated.high.max) ≈ truth atol = 8eps()
        if shape isa CIC
            @test found.estimated == 0 && found.extrapolated.high.max == 2
        end
    end
end

# With the acceleration 1/4 the two results differ by h^2/8 in x, which is 64h^2 of the allowed
# error. So an interval above 1/8 fails, and one up to 1/16 doubles the next one.
const SHARP = control(; atol = allowed(; x = 1 / 512))
falling(; error_control = SHARP, options...) = marker(; Ex = 1 / 4, error_control, options...)
# The length of a step, its refused and its accepted intervals and the next proposal.
const SEQUENCES = (
    ((;), [(5 / 16, [1 / 4], [1 / 8, 1 / 8, 1 / 16], 1 / 8), (3 / 8, [], fill(1 / 8, 3), 1 / 8)]),
    ((; n_sub = 2), [(5 / 16, [5 / 32], fill(5 / 64, 4), 5 / 64)]),
    (
        (; species_dt = [3 / 16]),
        [
            (5 / 16, [3 / 16], [3 / 32, 3 / 32, 3 / 32, 1 / 32], 1 / 16),
            (1 / 16, [], [1 / 16], 1 / 8),
            (1 / 16, [], [1 / 16], 1 / 8),
        ],
    ),
    # A particle may cross less than a quarter of the box.
    ((; v = (8, 0, 0)), [(1 / 8, [1 / 8], [1 / 16, 1 / 16], 1 / 8)]),
)
# The last and the next deadline after each step with species_dt = 3/16. One that falls on the
# end of a step waits for the next step.
const DEADLINES = [(3 // 16, 3 // 8), (3 // 16, 3 // 8), (3 // 8, 9 // 16)]

@testset "The error estimate chooses the intervals $options" for (options, steps) in SEQUENCES
    es, species = falling(; options...)
    speed, time = species[1].v[1][1], 0.0
    for (k, (dt, refused, accepted, next)) in enumerate(steps)
        step_empic!(es, species, 0)
        step_empic!(es, species, dt)
        time += dt
        report = electromagnetic_diagnostics(es, species)
        call = report.last_error_control_report
        @test [trial.dt for trial in call.rejections] == refused
        @test [interval.dt for interval in call.intervals] == accepted
        @test [interval.norm for interval in call.intervals] == 64 .* Q.(accepted) .^ 2
        fast = speed == 8
        @test all(trial -> trial.reason === (fast ? :travel : :embedded_defect), call.rejections)
        @test [trial.defect for trial in call.rejections] == (fast ? [1] : 64 .* Q.(refused) .^ 2)
        @test report.controller_next_h == next
        # Heun's method is exact for a constant force.
        @test species[1].x[1] == [mod(5 / 4 + speed * time + time^2 / 8, 4)]
        @test species[1].v[1] == [speed + time / 4]
        @test report.source_time == report.actual_elapsed == time && es.step[] == k
        haskey(options, :species_dt) || continue
        @test (only(report.last_deadline), only(report.next_deadline)) == DEADLINES[k]
    end
end

@testset "A relativistic trial must stay below the speed of light" begin
    es, species = marker(; Ex = 16, v = (0, 0, 0), relativistic = true)
    step_empic!(es, species, 1 / 16)
    call = electromagnetic_diagnostics(es, species).last_error_control_report
    @test only(call.rejections).reason === :unsupported_velocity
    @test [interval.dt for interval in call.intervals] == [1 / 32, 1 / 32]
end

@testset "A relativistic tracer crosses the seam in a uniform electric field" begin
    # With c = q/m = 1, the proper momentum grows at the rate Ex = 8.
    # The change in Lorentz factor is 8 times the distance travelled.
    x0, v0 = 15 / 4, 127 / 128
    u0 = v0 / sqrt(1 - v0^2)
    u(t) = u0 + 8t
    gamma(t) = hypot(1, u(t))
    x(t) = mod(x0 + (gamma(t) - gamma(0)) / 8, 4)
    v(t) = u(t) / gamma(t)
    for pair in (:projected_euler_heun_v1, :projected_euler_heun_icn_v1)
        errors = map((1 / 8, 1 / 16, 1 / 32)) do h
            settings = control(; pair, h_max = h)
            es, ps = marker(;
                Ex = 8,
                v = (v0, 0, 0),
                relativistic = true,
                start = false,
                error_control = settings,
            )
            ps[1].x[1][1] = x0
            init_empic!(es, ps)
            step_empic!(es, ps, 1 / 2)
            rows = electromagnetic_diagnostics(es, ps).last_error_control_report.intervals
            @test length(rows) == (1 / 2) / h && all(row -> row.dt == h, rows)
            high = only(first(rows).high.species)
            reference = empic_error_effectivity(es, ps; interval = 1).extrapolated.high
            @test Float64(reference.x) * TOLERANCE.x ≈ abs(high.x[1][1] - x(h)) rtol = 0.01
            @test Float64(reference.v) * TOLERANCE.v ≈ abs(high.v[1][1] - v(h)) rtol = 0.01
            (abs(ps[1].x[1][1] - x(1 / 2)), abs(ps[1].v[1][1] - v(1 / 2)))
        end
        for (coarse, fine) in zip(errors, Base.tail(errors)), component in (1, 2)
            @test 1.75 <= log2(coarse[component] / fine[component]) <= 2.25
        end
    end
end

@testset "The clocks keep the rounding of each step" begin
    es, species = marker()
    foreach(_ -> step_empic!(es, species, 0.1), 1:3)
    report = electromagnetic_diagnostics(es, species)
    @test es.time[] == 0.1 + 0.1 + 0.1 && report.source_time == 3Q(0.1)
    defect = Q(0.1 + 0.1 + 0.1) - 3Q(0.1)
    @test report.public_clock_defect == report.public_minus_actual == defect != 0
end

@testset "A step without enough work or intervals changes nothing" begin
    # The step tries four intervals and repeats the three accepted ones for its verification.
    # Each trial has two force stages, and the deadline needs one more.
    limited(; options...) = falling(; error_control = (; SHARP..., options...))
    es, species = limited(; max_trials = 7, max_force_evals = 15)
    step_empic!(es, species, 5 / 16)
    costs = electromagnetic_diagnostics(es, species).last_error_control_report.costs
    @test (costs.trials, costs.force_evals) == (7, 15)
    for (message, run) in (
        "trials work budget exhausted: required=7, cap=6" => limited(; max_trials = 6),
        "force_evals work budget exhausted: required=15" => limited(; max_force_evals = 14),
        "deposits work budget exhausted" => limited(; max_deposits = 20),
        "fft_calls work budget exhausted" => limited(; max_fft_calls = 40),
        "report_cells work budget exhausted" => limited(; max_report_cells = 100),
        "source gap fell below h_min" => limited(; h_min = 1 / 8),
        "accepted interval/event budget exhausted" => falling(; event_budget = 3),
        "nominal decision/event budget exhausted" =>
            falling(; event_budget = 3, species_dt = [3 / 16]),
    )
        check_rejected(() -> step_empic!(run..., 5 / 16), message, run...)
    end
end

@testset "A trial cannot resize a field or overwrite a deferred receipt" begin
    es, species = falling()
    step_empic!(es, species, 5 / 16)
    before = saved_state(es, species)
    work = es.collection
    row = first(work.schedule.phase.report.intervals)
    @test !haskey(row.stage0, :stencil)
    scratch = work.staged[1].x
    for source in (es.Ex, row.low.species[1].x[1], row.stage0.forces[1].E[1])
        work.staged[1].x = (source,)
        @test_throws "must not alias other solver storage" step_empic!(es, species, 1 / 16)
        work.staged[1].x = scratch
        @test !work.schedule.busy[]
        @test isempty(differences(saved_state(es, species), before))
    end
    step_empic!(es, species, 1 / 16)
    @test es.step[] == 2
end

@testset "A new schedule serves the next step" begin
    es, species = falling()
    step_empic!(es, species, 5 / 16)
    before = electromagnetic_diagnostics(es, species)
    set_empic1d_schedule!(es; error_control = (; SHARP..., h_max = 1 / 16), species_dt = [1 / 2])
    after = electromagnetic_diagnostics(es, species)
    @test (after.controller_next_h, after.species_dt) == (1 / 16, [1 / 2])
    for name in (:last_error_control_report, :admission_control, :next_deadline, :nominal_H)
        @test isempty(differences(contents(after[name]), contents(before[name])))
    end
    set_empic1d_schedule!(es; error_control = SHARP, n_sub = 2, event_budget = 32)
    after = electromagnetic_diagnostics(es, species)
    @test (after.controller_next_h, after.event_budget, es.n_sub) == (1 / 8, 32, 2)
end

@testset "The true error of an interval" begin
    # The reference divides the interval by 2, 4 and 8. A constant force has no other error than
    # that of Euler's method, h^2/8 in x.
    es, species = marker(; Ex = 1 / 4)
    check_inputs("requires an accepted" => () -> empic_error_effectivity(es, species))
    step_empic!(es, species, 1 / 16)
    before = saved_state(es, species)
    found = empic_error_effectivity(es, species)
    @test isempty(differences(saved_state(es, species), before))
    @test found.estimated == found.estimated_roles.x == 1 // 1024
    @test [level.substeps for level in found.levels] == [2, 4, 8]
    @test all(level -> level.low.max == level.low.x == 1 // 1024, found.levels)
    @test all(level -> level.high.max == level.change.max == 0, found.levels)
    @test found.effectivity == (low = 1, high = nothing) && found.contraction == [nothing, nothing]
    x = Q(5 // 4) + 1 // 128 + 1 // 2048
    @test found.references.finest.lifted[1][1] == [x] == found.references.extrapolated.lifted[1][1]
    @test (found.costs.ready.trials, found.costs.reference.trials) == (1, 2 + 4 + 8)

    # A gyration by the angle 1/16. Euler's and Heun's velocity differ by V*angle^2/2.
    angle, V = 1 / 16, 1 / 8
    es, species = marker(; Bz = 1, error_control = control(; atol = allowed(; v = 1 / 1024)))
    step_empic!(es, species, angle)
    found = empic_error_effectivity(es, species; interval = 1, refinements = 3)
    @test Float64(found.estimated) ≈ 1024 * V * angle^2 / 2 rtol = 1e-9
    # The method has the second order, and its error after 8 substeps is V*angle^3/6/4^3.
    v = [Float64(only(a)) for a in found.references.finest.v[1]]
    @test hypot(v[1] - V * cos(angle), v[2] + V * sin(angle)) ≈ V * angle^3 / 6 / 4^3 rtol = 0.01
    @test Float64.(found.contraction) ≈ [4, 4] rtol = 0.05
    @test found.effectivity.low ≈ 1 rtol = 0.05
    @test found.effectivity.high ≈ (V * angle^2 / 2) / (V * angle^3 / 6) rtol = 0.05

    es, species = marker(; error_control = control(; max_trials = 7))
    step_empic!(es, species, 1 / 16)
    observe(; options...) = () -> empic_error_effectivity(es, species; options...)
    @test observe(; refinements = 2)().costs.total.trials == 1 + 2 + 4
    plain = EMPIC1D(es.g, species)
    check_inputs(
        "trials work budget exhausted: required=8, cap=7" => observe(),
        "refinements must be an integer in 2:16" => observe(; refinements = 1),
        "refinements must be an integer in 2:16" => observe(; refinements = 17),
        "interval must be an integer index" => observe(; interval = true),
        "interval 0 is outside 1:1" => observe(; interval = 0),
        "interval 2 is outside 1:1" => observe(; interval = 2),
        "requires a full-time error_control" => () -> empic_error_effectivity(plain, species),
    )
end

@testset "All intervals share one admission replay and one budget" begin
    es, species = falling()
    step_empic!(es, species, 5 / 16)
    before = saved_state(es, species)
    all_steps = empic_error_effectivity(es, species; interval = :, refinements = 2)
    @test all_steps.costs.ready.trials == 4 # Three accepted intervals and one refusal.
    @test length(all_steps.observations) == 3
    for (i, observed) in enumerate(all_steps.observations)
        single = empic_error_effectivity(es, species; interval = i, refinements = 2)
        @test isequal(observed, Base.structdiff(single, (; single.costs)))
        @test single.costs.ready == all_steps.costs.ready
    end
    @test all_steps.costs.reference.trials == 3 * (2 + 4)
    @test isempty(differences(saved_state(es, species), before))

    # One interval fits in this budget. Replaying the three together must stop.
    es, species = falling(; error_control = (; SHARP..., max_trials = 16))
    step_empic!(es, species, 5 / 16)
    before = saved_state(es, species)
    @test_throws ArgumentError empic_error_effectivity(es, species; interval = :, refinements = 2)
    @test isempty(differences(saved_state(es, species), before))
    @test empic_error_effectivity(es, species; interval = 1, refinements = 2).interval == 1
end

@testset "A changed refusal cannot be reported, saved or replaced" begin
    es, species = falling(; error_control = (; SHARP..., max_trials = 9))
    step_empic!(es, species, 5 / 16)
    before = saved_state(es, species)
    schedule = es.collection.schedule
    rejections = schedule.phase.report.rejections
    row = only(rejections)
    report = electromagnetic_diagnostics(es, species)
    @test report.last_error_control_report.verification_costs.trials == 3
    @test report.observation_costs.trials == 4
    # Four replayed trials and six reference substeps exceed the cap by one.
    observe() = empic_error_effectivity(es, species; refinements = 2)
    @test_throws "trials work budget exhausted: required=10, cap=9" observe()
    rejections[1] = merge(row, (defect = row.defect + 1,))
    for operation in (
        () -> electromagnetic_diagnostics(es, species),
        observe,
        () -> H._checkpoint_state(es, species),
        () -> step_empic!(es, species, 0),
        () -> step_empic!(es, species, 1 / 16),
    )
        @test_throws "rejected trial differs from canonical replay" operation()
        @test !schedule.busy[]
    end
    rejections[1] = row
    @test isempty(differences(saved_state(es, species), before))
end

@testset "Refused input" begin
    with(; options...) = () -> marker(; error_control = control(; options...))
    schedule(; options...) = () -> set_empic1d_schedule!(first(marker()); options...)
    function after(change!; act! = (es, species) -> step_empic!(es, species, 1 / 16))
        es, species = marker()
        change!(es, species)
        return () -> act!(es, species)
    end
    waiting(dt) = after((es, species) -> nothing; act! = (run...) -> step_empic!(run..., dt))
    check_inputs(
        "requires the closed projected-pair" => () -> marker(; error_control = 1),
        "requires a supported projected-pair" => () -> marker(; error_control = TOLERANCE),
        "requires a supported projected-pair" => with(; extended_spectral_range = false),
        "unsupported coupled pair/metric/domain" => with(; pair = :other),
        "unsupported coupled pair/metric/domain" => () -> marker(; shape = PCS()),
        "Use PlanarNGPEMPICStepper" => () -> marker(; shape = NGP()),
        "require x/v/E/B/clock roles" => with(; atol = (; x = 1)),
        "require continuous x/v roles" => with(; atol = allowed(; E = (1,))),
        "one entry per ordered population" => with(; atol = allowed(; x = (1, 1))),
        "absolute tolerances must be positive" => with(; atol = allowed(; v = 0)),
        "relative tolerances must be in [0,1)" => with(; rtol = allowed(; v = 1)),
        "must be finite and real" => with(; atol = allowed(; v = Inf)),
        "disappears during conversion" => with(; atol = allowed(; v = big"1e-400")),
        "bounds must be positive and ordered" => with(; h_min = 1),
        "work caps must be positive" => with(; max_trials = 0),
        "requires species_dt and event_budget" => () -> marker(; species_dt = nothing),
        "cannot use species_stride" => () -> marker(; species_stride = [1]),
        "partition exceeds coupled event budget" => () -> marker(; n_sub = 65),
        "nearest rounding and gradual underflow" => () -> without_subnormals(marker),
        "cannot use species_stride" => schedule(; species_stride = [1]),
        "must fit a positive Int" => schedule(; n_sub = 0),
        "partition exceeds event budget" => schedule(; n_sub = 65),
        "policies must match construction" =>
            schedule(; error_control = control(; extended_spectral_range = true)),
        "seed fields must be finite" => after((es, _) -> es.Ex[1] = NaN; act! = init_empic!),
        "must survive conversion" => waiting(big"1e-400"),
        "requires finite dt" => waiting(Inf),
        "requires nonnegative dt" => waiting(-1),
        "initialize coupled full-time data" => () -> step_empic!(marker(; start = false)..., 1),
        "physical field/clock changed" => after((es, _) -> es.Ex[1] = 1),
        "component identity changed" => after((_, species) -> species[1].x[1][1] = 1),
    )
end

@testset "One call at a time" begin
    es, species = marker()
    step_empic!(es, species, 1 / 16)
    saved = H._checkpoint_state(es, species)
    es.collection.schedule.busy[] = true
    for operation in (
        () -> init_empic!(es, species),
        () -> step_empic!(es, species, 1 / 16),
        () -> electromagnetic_diagnostics(es, species),
        () -> set_empic1d_schedule!(es; n_sub = 2),
        () -> empic_error_effectivity(es, species),
        () -> H._checkpoint_state(es, species),
        () -> H._restore_checkpoint_state!(es, species, saved),
    )
        @test_throws "already has an active operation" operation()
    end
end
