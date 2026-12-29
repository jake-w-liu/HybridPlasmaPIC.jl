# The two Float32 sheet cases where repeatedly rounding the public position
# loses more than 6e-5 of the amplitude. Use a direct odd Fourier Green matrix,
# independent piecewise clouds and a Float64 drift to check every marker.
using HybridPlasmaPIC, Test, Main.TestSupport
include("support/saved_states.jl")
const H = HybridPlasmaPIC

function sheet_solution(shape, q, x, v)
    n, dt, L = 128, 1 / 128, 8
    # Pair the opposite Fourier modes of -i/k. The zero and Nyquist
    # modes vanish, and each mobile population supplies 1 or 1/2 per cell.
    kernel = [sum(sinpi(2j * k / n) / k for k = 1:63) * L / (pi * n) for j = 0:n-1]
    G = [kernel[mod(i - j, n)+1] for i = 1:n, j = 1:n]
    W = zeros(n, length(q))
    for step = 1:128
        x .= mod.(x .+ dt .* v, L)
        fill!(W, 0)
        for p in eachindex(x)
            y = x[p] * n / L
            center = round(Int, y)
            for i = center-1:center+1
                r = abs(i - y)
                W[mod(i, n)+1, p] = if shape isa CIC
                    max(1 - r, 0)
                else
                    r < 0.5 ? 0.75 - r^2 : (1.5 - r)^2 / 2
                end
            end
        end
        E = G * (W * q) / (length(q) ÷ n)
        v .+= (step == 128 ? dt / 2 : dt) .* q .* (W' * E)
    end
    return x, v
end

@testset "Compensated sheets agree with direct Fourier forces" for (shape, signs) in (
    (CIC(), (-1,)),
    (TSC(), (-1, 1)),
)
    g = FourierGrid((128,), (8.0f0,))
    starts = ((0:127) .+ 0.5) / 16
    q = repeat(Float64[signs...]; inner = 128)
    x = repeat(starts, length(signs))
    v = -q .* cospi.(x ./ 4) ./ 16
    species = [ParticleSet{1,Float32}(128; q = s, m = 1) for s in signs]
    for (i, ps) in enumerate(species)
        copyto!(ps.x[1], starts)
        ps.v[1] .= v[(i-1)*128+1:i*128]
        fill!(ps.weight, 1 / (16length(signs)))
    end
    es = ElectrostaticPIC(
        g,
        species;
        shape,
        background_charge = -sum(signs),
        particle_coordinates = :compensated,
    )
    init_espic!(es, species)
    for _ = 1:128
        step_espic!(es, species, 1 / 128)
    end
    d = electrostatic_diagnostics(es, species)
    @test d.net_charge == 0
    @test d.velocity_time_offset == -1 / 256
    @test abs(Float64(d.deposited_charge)) / 8 <= 16eps(Float32)
    @test all(isfinite, (d.field, d.total))
    # Synchronize the last half-kick for the same endpoint comparison.
    for ps in species
        gather_vector!(es.Ep, es.E, ps, g, shape)
        ps.v[1] .+= ps.q .* es.Ep[1] ./ 256
    end
    xe, ve = sheet_solution(shape, q, x, v)
    Δx = vcat((ps.x[1] for ps in species)...) - xe
    Δv = vcat((ps.v[1] for ps in species)...) - ve
    @test 16max(maximum(abs, rem.(Δx, 8, RoundNearest)), maximum(abs, Δv)) < 6e-5
end

function free_stream(; policy = :compensated, shape = CIC())
    g = FourierGrid((4,), (8.0f0,))
    ps = ParticleSet{1,Float32}(3; q = 0, m = 1)
    ps.x[1] .= (4, 0, 0.25)
    ps.v[1] .= (2.0^-24, -2.0^-25, 2.0^40)
    rows = [ps, ParticleSet{1,Float32}(0; q = 0, m = 1)]
    es = ElectrostaticPIC(g, rows; shape, particle_coordinates = policy)
    return init_espic!(es, rows), rows
end

@testset "Drifts retain small increments and the phase of a many-turn flight" begin
    es, rows = free_stream()
    ps = first(rows)
    for dt in (1, 0, 2, 1, 4)
        step_espic!(es, rows, dt)
        poisson_E!(es)
    end
    # At the negative seam 8 - 2^-22 is a tie, rounded to 8 and wrapped to 0.
    @test ps.x[1] == [nextfloat(4.0f0), 0.0f0, 0.25f0]
    step_espic!(es, rows, 1)
    @test ps.x[1][2] == prevfloat(8.0f0)
    init_espic!(es, rows)
    @test all(iszero, only.(H._checkpoint_state(es, rows).offsets[1]))
    standard, native = free_stream(; policy = nothing)
    for _ = 1:8
        step_espic!(standard, native, 1)
    end
    @test native[1].x[1][1] == 4
    @test !haskey(H._checkpoint_state(standard, native), :offsets)
end

@testset "A drift beyond a midpoint rounds toward the neighboring marker" begin
    for (δ, v) in ((2.0^-22, 2.0f0^-80), (-2.0^-23, -2.0f0^-80))
        x, r = H._espic_compensated_drift(4.0f0, δ, v, 1.0f0, 8.0f0)
        @test x == (v > 0 ? nextfloat(4.0f0) : prevfloat(4.0f0))
        @test Float32(big(x) + big(r)) == x
    end
end

@testset "Edits and failed steps keep the correct drift history" begin
    es, rows = free_stream()
    ps = first(rows)
    step_espic!(es, rows, 1)
    step_espic!(es, rows, 0)
    before = H._checkpoint_state(es, rows)
    @test before.offsets[1] == [(2.0^-24,), (-2.0^-25,), (0.0,)]
    # A new marker can match the position and id of an older one.
    for a in (ps.x..., ps.v..., ps.weight, ps.id, ps.tag)
        push!(a, a[1])
    end
    ps.id[2] += 1
    poisson_E!(es)
    @test H._checkpoint_state(es, rows).offsets[1] == [(2.0^-24,), (0.0,), (0.0,), (0.0,)]
    ps.x[1][1] = 3
    poisson_E!(es)
    ps.x[1][1] = 4
    poisson_E!(es)
    @test all(iszero, only.(H._checkpoint_state(es, rows).offsets[1]))
    step_espic!(es, rows, 1)
    # The first species has already staged its new drift when the next fails.
    second = rows[2]
    for a in (second.x..., second.v..., second.weight, second.id, second.tag)
        push!(a, 0)
    end
    second.v[1][1] = floatmax(Float32)
    poisson_E!(es)
    check_rejected(() -> step_espic!(es, rows, 2), "position", es, rows)
    second.v[1][1] = 0
    step_espic!(es, rows, 1)
    @test H._checkpoint_state(es, rows).offsets[1][1] == (2.0^-23,)
    history = es.collection.coordinates
    history.proposed[1] = history.accepted[1]
    @test_throws "drift buffers must be independent" step_espic!(es, rows, 1)
end

@testset "A restart can replace a different number of markers on several axes" begin
    g = FourierGrid((4, 3), (8.0f0, 3.0f0))
    function ready(n)
        p = ParticleSet{2,Float32}(n; q = 0, m = 1)
        fill!(p.x[1], 4)
        fill!(p.v[1], 2.0^-24)
        fill!(p.v[2], -2.0^-25)
        rows = [p]
        es = ElectrostaticPIC(g, rows; particle_coordinates = :compensated)
        return init_espic!(es, rows), rows
    end
    source, original = ready(3)
    step_espic!(source, original, 1)
    dest, copyrows = ready(1)
    step_espic!(dest, copyrows, 2)
    @test (nparticles(original[1]), nparticles(copyrows[1])) == (3, 1)
    H._restore_checkpoint_state!(dest, copyrows, H._checkpoint_state(source, original))
    step_espic!(dest, copyrows, 4)
    @test copyrows[1].x == (fill(nextfloat(4.0f0), 3), fill(prevfloat(3.0f0), 3))
    without_subnormals() do
        @test_throws "gradual underflow" step_espic!(dest, copyrows, 1)
    end
end

@testset "Both restart formats carry only accepted drift remainders" begin
    refused = [
        "unsupported electrostatic checkpoint schema" => put(1, :schema_version),
        "missing required fields: offsets" => s -> Base.structdiff(s, NamedTuple{(:offsets,)}),
        "coordinate policy differs" => put(:other, :particle_coordinates),
        "offset populations" => put(nothing, :offsets),
        "offset count" => put(row -> row[1:2], :offsets, 1),
        "rounding remainder" => put(NaN, :offsets, 1, 1, 1),
        "rounding remainder" => put(nextfloat(2.0^-22), :offsets, 1, 1, 1),
        "rounding remainder" => s -> (; s..., primed = false, last_dt = 0.0f0),
    ]
    advance!(es, rows) = step_espic!(es, rows, es.primed[] ? 8 : 1)
    check_restart(free_stream, advance!; refused)
    check_restart(() -> free_stream(; shape = TSC()), advance!)
    native, rows = free_stream(; policy = nothing)
    es, ps = free_stream()
    early = H._checkpoint_state(es, ps)
    @test early.schema_version === 3
    @test early.shape === CIC()
    @test_throws "unsupported electrostatic checkpoint schema" H._restore_checkpoint_state!(
        native,
        rows,
        early,
    )
    @test_throws "unexpected electrostatic checkpoint coordinate history" H._restore_checkpoint_state!(
        native,
        rows,
        (; early..., schema_version = 1),
    )
    @test_throws "unsupported electrostatic checkpoint schema" H._restore_checkpoint_state!(
        es,
        ps,
        H._checkpoint_state(native, rows),
    )
    @test_throws "particle_coordinates requires" free_stream(; policy = :unsafe)
    @test_throws "particle_coordinates requires" ElectrostaticPIC(
        FourierGrid((4,), (8.0,)),
        ParticleSet{1,Float64}[];
        particle_coordinates = :compensated,
    )
    @test_throws "requires native particle coordinates" CollisionalElectrostaticPIC(
        es,
        ps;
        dt = 1,
        rng = nothing,
        coulomb_log = 0,
        epsilon0 = 1,
        weight_to_number = 1,
    )
end
