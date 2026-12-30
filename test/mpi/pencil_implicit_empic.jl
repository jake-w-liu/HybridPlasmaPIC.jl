# Synchronous Maxwell and particle rows are coupled across physical pencils.
using HybridPlasmaPIC, Test, Main.TestSupport
import Random
include("../support/pencil_fields.jl")
include("../support/implicit_em.jl")

const COMM = MPI.COMM_WORLD
const RANKS = Int(MPI.Comm_size(COMM))
const SIDE = max(5, RANKS | 1)
const SIZE = (SIDE, SIDE, SIDE)
const LENGTHS = SIZE ./ 2
const TOL = 1e-10
const C = 2
const OPTIONS = (c = C, nonlinear_atol = TOL, nonlinear_rtol = 0, memory = 3)
const MOBILITY = [true, true, false]
pencils(T = Float64; layout = (RANKS, 1)) =
    distributed_fourier_grid(SIZE, T.(LENGTHS); process_grid = layout)
fields(f) = (f.E..., f.B..., f.J..., f.Jraw..., f.rho_n, f.rho_np1)
state(m) = contents(
    map(parent, fields(m.fields)),
    m.owners,
    m.initialized[],
    m.step[],
    m.time[],
    m.last_dt[],
    m.last_report,
    m._legacy_projection,
    m.source_bindings,
    m._population_counts,
)
message(rank, text) = RANK == rank ? text : "another rank"
function shared_directory(f)
    directory = MPI.bcast(RANK == 0 ? mktempdir() : "", 0, COMM)
    try
        return f(directory)
    finally
        MPI.Barrier(COMM)
    end
end

@testset "A single pencil can carry the entire Gauss defect in $T" for T in (Float32, Float64)
    n = (5, 11, 5)
    layout = RANKS > 4 ? (RANKS ÷ 2, 2) : (RANKS, 1)
    g = distributed_fourier_grid(n, T.(n); process_grid = layout)
    ps = ParticleSet{3,T}[]
    st = distributed_implicit_empic(g, ps)
    a = st.fields.E[2]
    fill!(parent(a), T(4608))
    init!(st, ps)
    @test iszero(implicit_em_diagnostics(st).gauss)
    level, direction = T === Float32 ? (T(91), 1) : (T(94), -1)
    perturb(k) = fill_cells!(c -> c[2] == 0 ? nextfloat(level, k * direction) : level, a)
    perturb(3)
    expected = 3eps(level) * pi / (11sinpi(1 / 11))
    @test implicit_em_diagnostics(st).gauss ≈ expected rtol = 32eps(T)
    perturb(5)
    before = state(st)
    @test_throws HybridPlasmaPIC._ImplicitEMTrialError step!(st, ps, zero(T))
    @test_throws HybridPlasmaPIC._ImplicitEMTrialError implicit_em_diagnostics(st)
    @test state(st) == before && !st.busy
end

@testset "Transverse levels and one longitudinal pulse on a split line in $T" for T in
                                                                                  (Float32, Float64)

    n = (5, 11, 5)
    layout = RANKS > 4 ? (RANKS ÷ 2, 2) : (RANKS, 1)
    g = distributed_fourier_grid(n, T.(n); process_grid = layout)
    ps = ParticleSet{3,T}[]
    st = distributed_implicit_empic(g, ps)
    init!(st, ps)
    a = st.fields.E[2]
    fill_cells!(c -> c[3] == 0 ? T(4608) : zero(T), a)
    saved = copy(parent(a))
    init!(st, ps)
    @test parent(a) == saved && iszero(implicit_em_diagnostics(st).gauss)
    level, direction = T === Float32 ? (T(91), 1) : (T(94), -1)
    function pulse!(field, k)
        fill_cells!(field) do c
            c[3] == 0 || return zero(T)
            c[2] == 0 ? nextfloat(level, k * direction) : level
        end
    end
    pulse!(a, 3)
    unit = eps(level) * pi / (11sinpi(1 / 11))
    @test implicit_em_diagnostics(st).gauss ≈ 3unit rtol = 32eps(T)
    # All three constraints use their own line levels. The largest
    # derivative of the y pulse is at the first neighbor on either side.
    pulse!(st.fields.B[2], -5)
    pulse!(st.fields.J[2], 7)
    defects = EXT._implicit_divergences!(st, st.fields, T(1 / 4))
    for (value, factor) in zip(defects, (7 / 4, 3, 5))
        @test Float64(value) ≈ factor * unit rtol = 32eps(T)
    end
    fill!(parent(st.fields.B[2]), zero(T))
    fill!(parent(st.fields.J[2]), zero(T))
    pulse!(a, 5)
    before = state(st)
    @test_throws HybridPlasmaPIC._ImplicitEMTrialError step!(st, ps, zero(T))
    @test_throws HybridPlasmaPIC._ImplicitEMTrialError implicit_em_diagnostics(st)
    @test state(st) == before && !st.busy

    # Different constants on either side of a rank seam still need the
    # initial longitudinal projection, even when each local line is flat.
    split = first(st._layout.by_rank[1][2])
    stop = last(st._layout.by_rank[1][2])
    fill_cells!(c -> c[2] + 1 in split:stop ? one(T) : zero(T), a)
    init!(st, ps)
    @test maximum(abs, parent(a) .- (stop - split + 1) / n[2]) <= 32eps(T)
end

@testset "Trial projections see transverse levels and rank seams in $T" for T in (Float32, Float64)
    n = (5, 11, 5)
    layout = RANKS > 4 ? (RANKS ÷ 2, 2) : (RANKS, 1)
    g = distributed_fourier_grid(n, T.(n); process_grid = layout)
    build(ps; kwargs...) = distributed_implicit_empic(g, ps; n_sub = 2, kwargs...)
    mine = RANK+1:RANKS:prod(n)
    check_transverse_trial(T, n, mine, build, (a, x) -> fill_cells!(x, a))

    # A current along y is constant on every local line, but changes
    # at a rank seam. The correction must retain only its global mean.
    ps = [ParticleSet{3,T}(length(mine); q, m = 1) for q in (1, -1)]
    st = build(ps; mobile = [true, false])
    stop = minimum(owned -> last(owned[2]), st._layout.by_rank)
    @test 0 < stop < n[2]
    cells = CartesianIndices(n)
    for (j, i) in enumerate(mine)
        for p in ps
            p.id[j], p.weight[j] = i, one(T)
            for k = 1:3
                p.x[k][j] = cells[i][k] - 1
            end
        end
        ps[1].v[2][j] = cells[i][2] > stop ? one(T) : zero(T)
    end
    init!(st, ps)
    @test step!(st, ps, T(2)^(-precision(T) - 16)) === st
    @test iszero(largest_error(c -> T(c[2] >= stop), st.fields.Jraw[2]))
    @test maximum(abs, parent(st.fields.J[2]) .- (n[2] - stop) / n[2]) <= 32eps(T)
end

@testset "A residual tied on one pencil rejects all pencils in $T" for T in (Float32, Float64)
    layout = RANKS > 4 ? (RANKS ÷ 2, 2) : (RANKS, 1)
    g = distributed_fourier_grid(ROW_CELLS, T.(ROW_CELLS); process_grid = layout)
    build(ps; kwargs...) = distributed_implicit_empic(g, ps; kwargs...)
    check_tied_rows(T, build, RANK == 0)
end

@testset "Opposing longitudinal currents on separate pencils in $T" for T in (Float32, Float64)
    layout = (RANKS ÷ 2, 2)
    g = distributed_fourier_grid(DC_CELLS, T.(DC_CELLS); process_grid = layout)
    build(ps; kwargs...) = distributed_implicit_empic(g, ps; kwargs...)
    function full_grid(field)
        # Each global cell has a single owner. Reconstruct the tiny
        # source grids independently of the solver's spectral layout.
        values = zeros(T, DC_CELLS)
        local_cells = PencilArrays.global_view(field)
        for I in CartesianIndices(local_cells)
            values[I] = local_cells[I]
        end
        MPI.Allreduce!(values, +, COMM)
        return values
    end
    check_projection_dc(
        T,
        build,
        RANK+1:RANKS:prod(DC_CELLS),
        (a, x) -> fill_cells!(x, a),
        full_grid,
    )
    check_projection_planes(T, build, RANK+1:RANKS:prod(DC_CELLS), (a, x) -> fill_cells!(x, a))
    # Removing a large gradient must leave both a small uniform mode
    # and an independent transverse wave at their original scale.
    empty = ParticleSet{3,T}[]
    st = build(empty)
    tiny, large = nextfloat(zero(T)), floatmax(T) / 4
    for small in (3tiny, 6000tiny)
        fill_cells!(cell -> (large, small, -large)[cell[3]+1], st.fields.E[3])
        wave = cell -> (small, -small, zero(T))[cell[3]+1]
        fill_cells!(wave, st.fields.E[1])
        init!(st, empty)
        @test all(==(small / 3), parent(st.fields.E[3]))
        @test iszero(largest_error(wave, st.fields.E[1]))
    end
    # A large retained uniform field still forces scaling. Recover
    # the independent mean after the inverse transform in this case.
    fill!(parent(st.fields.E[1]), large / 1024)
    fill_cells!(cell -> (large, 6000tiny, -large)[cell[3]+1], st.fields.E[3])
    init!(st, empty)
    @test all(==(2000tiny), parent(st.fields.E[3]))
end

@testset "Raw and projected pencil Maxwell residuals in $T" for T in (Float32, Float64)
    layout = RANKS > 4 ? (RANKS ÷ 2, 2) : (RANKS, 1)
    g = distributed_fourier_grid(ROW_CELLS, T.(ROW_LENGTHS); process_grid = layout)
    set_by!(a, amplitude) = fill_cells!(cell -> amplitude * cospi(2cell[2] / 5), a)
    global_max(x) = MPI.Allreduce(x, max, COMM)
    for mixed in (false, true)
        ps = row_plasma(T, mixed; empty = RANK != 0)
        st = distributed_implicit_empic(g, ps; c = 2, mobile = [true, false])
        check_maxwell_rows!(st, ps, mixed, set_by!, global_max, () -> state(st))
    end
end

if RANKS in (2, 4, 8)
    @testset "A small raw Maxwell row can still miss the projected tolerance" begin
        # Preserve the nested sample and cyclic initial ownership used by
        # the charged wave study. The second raw Newton update previously
        # left an Ampere row above 1e-11 on the projected endpoint.
        m = 1024
        lengths = (1.5, 8.0, 2.5)
        grid = distributed_fourier_grid((3, 9, 5), lengths; process_grid = (2, RANKS ÷ 2))
        positions = rand(Random.Xoshiro(89105), 3, 4096)
        for k = 1:3
            positions[k, :] .*= lengths[k]
        end
        species = map([-1, 1]) do q
            ids = (RANK+1):RANKS:m
            ps = ParticleSet{3,Float64}(length(ids); q, m = 1)
            for (i, id) in enumerate(ids)
                ps.id[i] = id
                ps.weight[i] = prod(lengths) / m
                for k = 1:3
                    ps.x[k][i] = positions[k, id]
                end
            end
            ps
        end
        limit = 1e-11
        st = distributed_implicit_empic(
            grid,
            species;
            mobile = [true, false],
            c = 2.0,
            nonlinear_atol = limit,
            nonlinear_rtol = 0,
            memory = 5,
        )
        phase(cell) = cispi(-2cell[2] / 9) / 8
        fill_cells!(cell -> imag(phase(cell)), st.fields.E[1])
        fill_cells!(cell -> real(phase(cell)), st.fields.E[3])
        init!(st, species)
        h = 1 / 128
        @test step!(st, st.owners, h) === st
        d = implicit_em_diagnostics(st)
        r = d.last_report
        @test max(r.velocity_residual, r.electric_residual, r.magnetic_residual) <= limit
        @test max(r.gauss, r.continuity, r.magnetic_divergence) <= 256eps()
        @test st.step[] == 1 && st.time[] == h && d.particle_charge == 0
        a = mod.(positions[2, 1:m] .* (9 / lengths[2]), 1)
        curvature = 1 - 4sinpi(1 / 9)^2 * sum(t -> t * (1 - t), a) / m
        @test abs(2Float64(d.kinetic) / (prod(lengths) * (h / 8)^2) - curvature) < 2e-4
    end
end

@testset "A transverse vacuum wave takes the implicit midpoint phase" begin
    grid = pencils()
    empty = ParticleSet{3,Float64}[]
    model = distributed_implicit_empic(grid, empty; OPTIONS...)
    wave(cell) = cospi(2cell[2] / SIDE)
    fill_cells!(wave, model.fields.E[3])
    fill_cells!(cell -> wave(cell) / C, model.fields.B[1])
    @test init!(model, empty) === model
    h = 1 / 2
    @test step!(model, empty, h) === model
    phase = 2atan(C * pi * h / LENGTHS[2])
    expected(cell) = cos(2pi * cell[2] / SIDE - phase)
    @test largest_error(expected, model.fields.E[3]) <= 32TOL
    @test largest_error(cell -> expected(cell) / C, model.fields.B[1]) <= 32TOL
    @test model.last_report.linear_iterations == model.last_report.newton_iterations > 0
    @test length(model.work.z) == 6length(parent(model.fields.rho_n)) < 6prod(SIZE)
    @test model.last_report.particle_work == model.last_report.current_work == 0
    @test abs(model.last_report.delta_field) <= 32TOL * prod(LENGTHS)
    @test all(a -> all(iszero, parent(a)), (model.fields.J..., model.fields.Jraw...))
    raw = parent(model.fields.Jraw[1])
    RANK == 1 && (raw[1] = 1)
    @test_throws "without mobile weight" implicit_em_diagnostics(model)
    RANK == 1 && (raw[1] = 0)
    @test step!(model, empty, 0) === model

    # The sole weighted marker lives on another rank. Its charge is
    # zero, so a current cannot come from it on either pencil.
    neutral = [ParticleSet{3,Float64}(Int(RANK == 0); q = 0, m = 1)]
    foreach(x -> fill!(x, 0.0), neutral[1].x)
    fill!(neutral[1].v[1], 1 / 4)
    probe = distributed_implicit_empic(grid, neutral; OPTIONS...)
    init!(probe, neutral)
    step!(probe, neutral, h)
    RANK == 1 && fill!(parent(probe.fields.J[2]), 1.0)
    @test_throws "without mobile weight" step!(probe, neutral, 0)
    RANK == 1 && fill!(parent(probe.fields.J[2]), 0.0)
    @test step!(probe, neutral, 0) === probe
end

@testset "A remote resting pair cannot source a current without a Newton update" begin
    ps = [ParticleSet{3,Float64}(Int(RANK == 0); q, m = 1) for q in (-1, 1)]
    st = distributed_implicit_empic(pencils(), ps; n_sub = 2, OPTIONS...)
    init!(st, ps)
    step!(st, ps, 1 / 4)
    @test iszero(st.last_report.newton_iterations)
    before = state(st)
    shared_directory() do dir
        path = save_mpi_checkpoint(dir, st)
        intact = read(path)
        RANK == 1 && (parent(st.fields.Jraw[3])[1] = 1)
        message = "without mobile weight or charge motion"
        @test_throws message implicit_em_diagnostics(st)
        @test_throws message step!(st, ps, 0)
        @test_throws message step!(st, ps, 1 / 4)
        @test_throws message save_mpi_checkpoint(dir, st)
        @test read(path) == intact && !st.busy
        @test load_mpi_checkpoint!(st, dir) === st
        @test state(st) == before
    end
    @test step!(st, ps, 1 / 4) === st

    # One electron on one pencil can supply current on other pencils.
    rows = [ParticleSet{3,Float64}(Int(RANK == 0); q, m = 1) for q in (-1, 1)]
    RANK == 0 && (rows[1].v[2][1] = 1 / 2)
    moving = distributed_implicit_empic(pencils(), rows; OPTIONS...)
    init!(moving, rows)
    step!(moving, rows, eps())
    @test iszero(moving.last_report.newton_iterations)
    @test MPI.Allreduce(maximum(abs, parent(moving.fields.Jraw[2])), max, COMM) > 0
    @test step!(moving, rows, 0) === moving
    raw = parent(moving.fields.Jraw[3])
    RANK == 1 && (raw[1] = 1)
    @test_throws "without motion along its axis" step!(moving, rows, 0)
    RANK == 1 && (raw[1] = 0)
    @test step!(moving, rows, 0) === moving

    # The y pencil on rank one has no charges. A z current there has
    # zero divergence and zero work, but exceeds the recorded zero row.
    rows = [ParticleSet{3,Float64}(Int(RANK == 0); q, m = 1) for q in (-1, 1)]
    for row in rows, axis in row.v
        fill!(axis, 0.5)
    end
    pair = distributed_implicit_empic(pencils(), rows; n_sub = 2, OPTIONS...)
    init!(pair, rows)
    step!(pair, rows, 1 / 4)
    @test iszero(pair.last_report.newton_iterations) && iszero(pair.last_report.electric_residual)
    intact = state(pair)
    shared_directory() do dir
        path = save_mpi_checkpoint(dir, pair)
        bytes = read(path)
        # Give every rank the same balanced but physically impossible
        # ledger. Even a pencil without particles must reject the work.
        report = pair.last_report
        z = zero(report.particle_work)
        u = one(z)
        record = EXT._implicit_report_record(report)
        bad = (; record..., particle_work = u, defects = (-u, u, z, z))
        pair.last_report = typeof(report)(values(bad)...)
        work_error = "electric work on zero endpoint fields"
        @test_throws work_error implicit_em_diagnostics(pair)
        @test_throws work_error step!(pair, rows, 0)
        @test_throws work_error step!(pair, rows, 1 / 4)
        @test_throws work_error save_mpi_checkpoint(dir, pair)
        @test read(path) == bytes && !pair.busy
        pair.last_report = report
        @test state(pair) == intact
        if RANK == 1
            fill!(parent(pair.fields.J[3]), 1)
            fill!(parent(pair.fields.Jraw[3]), 1)
        end
        message = "current differs from the recorded Ampère residual"
        @test_throws message implicit_em_diagnostics(pair)
        @test_throws message step!(pair, rows, 0)
        @test_throws message step!(pair, rows, 1 / 4)
        @test_throws message save_mpi_checkpoint(dir, pair)
        @test read(path) == bytes && !pair.busy
        @test load_mpi_checkpoint!(pair, dir) === pair
        @test state(pair) == intact
    end
    @test step!(pair, rows, 1 / 4) === pair
end

@testset "The magnetic defect and the closing field maximum can live on different ranks" begin
    tol = 1e-3
    empty = ParticleSet{3,Float64}[]
    st = distributed_implicit_empic(pencils(), empty; OPTIONS..., constraint_rtol = tol)
    fill!(parent(st.fields.B[3]), 8)
    init!(st, empty)
    step!(st, empty, 1 / 2)
    before = state(st)
    # The pencils divide y. A jump in Bz across them has no divergence.
    # A single change in Bx gives a known peak from the odd Fourier derivative.
    trial = st.work.endpoint.B
    RANK == 0 || fill!(trial[3], 0)
    slope = π / (LENGTHS[1] * sinpi(1 / SIDE))
    RANK == 1 && (trial[1][1] = 2tol / slope)
    report() = EXT._implicit_pencil_report(st, 1 / 2, 1)
    @test report().magnetic_divergence ≈ 2tol / 16
    fill!(trial[3], 0)
    @test_throws "constraint_tolerance" report()
    @test state(st) == before
    @test step!(st, empty, 1 / 2) === st
end

# One pair per cell. Each species has density 2. The mobile species has
# charge -1 and mass 2, so the squared plasma frequency equals one.
@testset "The uniform plasma oscillation has the correct charge, mass and volume" begin
    grid = pencils(Float32; layout = (1, RANKS))
    cells = CartesianIndices(SIZE)
    mine = RANK+1:RANKS:length(cells)
    species = [ParticleSet{3,Float32}(length(mine); q, m) for (q, m) in ((-1, 2), (1, 7))]
    for ps in species
        for (p, i) in enumerate(mine), d = 1:3
            ps.x[d][p] = (cells[i][d] - 1) / 2
        end
        ps.weight .= 1 / 4
        ps.id .= mine
    end
    tol = 2.0f-5
    model = distributed_implicit_empic(
        grid,
        species;
        c = C,
        mobile = [true, false],
        nonlinear_atol = tol,
        nonlinear_rtol = 0,
    )
    fill!(parent(model.fields.E[3]), 1)
    init!(model, species)
    h = 0.5f0
    step!(model, species, h)
    expected = (1 - (h / 2)^2) / (1 + (h / 2)^2)
    velocity = -(h / 2) / (1 + (h / 2)^2)
    @test maximum(abs, parent(model.fields.E[3]) .- expected) <= 32tol
    @test maximum(abs, species[1].v[3] .- velocity) <= 32tol
    @test maximum(abs, parent(model.fields.J[3]) .+ velocity) <= 32tol
    @test all(iszero, species[2].v[3])
    @test implicit_em_diagnostics(model).particle_charge == 0
    # Only one rank loses its velocities. The kinetic gain is global and
    # started from rest, so every rank must reject the impossible history.
    before = copy(species[1].v[3])
    RANK == 1 && fill!(species[1].v[3], 0)
    @test_throws "opening kinetic energy and momentum" implicit_em_diagnostics(model)
    @test_throws "opening kinetic energy and momentum" step!(model, species, 0)
    copyto!(species[1].v[3], before)
    @test step!(model, species, 0) === model

    # Uniform transverse changes preserve both divergence constraints.
    # A single pencil cannot inject arbitrary amounts of field energy.
    altered = parent(model.fields.E[1])
    original = copy(altered)
    RANK == 1 && fill!(altered, 128)
    @test_throws "opening field energy" implicit_em_diagnostics(model)
    @test_throws "opening field energy" step!(model, species, 0)
    copyto!(altered, original)
    @test step!(model, species, 0) === model

    # Removing all raw current is inconsistent with the global work.
    raw = parent(model.fields.Jraw[3])
    original_raw = copy(raw)
    fill!(raw, 0)
    @test_throws "current differs from the reported grid work" implicit_em_diagnostics(model)
    copyto!(raw, original_raw)
    @test step!(model, species, 0) === model
end

function population(T = Float64; empty = false)
    species = [
        ParticleSet{3,T}(empty ? 0 : n; q, m) for
        (q, m, n) in ((-1, 1, 2), (1, 2, 1), (1 / 2, 3, 1))
    ]
    empty && return species
    for (s, ps) in enumerate(species)
        ps.weight .= s == 3 ? 1 / 4 : 1 / 8
        for p in eachindex(ps.weight)
            ps.id[p] = 100s + p
            ps.tag[p] = 10s + p
            ps.x[1][p], ps.x[2][p], ps.x[3][p] = s / 4, p / 64, s / 32
        end
    end
    species[1].v[2] .= [-3.25, 1.125]
    species[1].v[3] .= [-0.625, 0.75]
    species[2].v[1][1] = -1 / 2
    return species
end

function seed!(model)
    for (field, wave) in (
        (model.fields.E[3], x -> cospi(2x[2] / SIDE) / 3),
        (model.fields.E[1], x -> sinpi(2x[3] / SIDE) / 5),
        (model.fields.B[1], x -> cospi(2x[2] / SIDE) / 6),
    )
        if field isa Array
            for I in CartesianIndices(field)
                field[I] = wave(Tuple(I) .- 1)
            end
        else
            fill_cells!(wave, field)
        end
    end
    return model
end

function charged(grid; empty = false, options...)
    mine = population(; empty = empty || RANK != 0)
    return seed!(distributed_implicit_empic(grid, mine; mobile = MOBILITY, OPTIONS..., options...))
end
function compare(model, serial)
    for (pencil, reference) in zip(fields(model.fields), fields(serial.fields))
        @test largest_error(reference, pencil) <= 128TOL
    end
    for (mine, reference) in zip(model.owners, serial.owners)
        for i in eachindex(reference.id)
            @test MPI.Allreduce(count(==(reference.id[i]), mine.id), +, COMM) == 1
        end
        for (i, id) in enumerate(mine.id)
            j = only(findall(==(id), reference.id))
            @test mine.weight[i] == reference.weight[j]
            @test mine.tag[i] == reference.tag[j]
            for (a, b) in zip((mine.x..., mine.v...), (reference.x..., reference.v...))
                @test abs(a[i] - b[j]) <= 128TOL
            end
        end
    end
    d, expected = implicit_em_diagnostics(model), implicit_em_diagnostics(serial)
    @test abs(d.total - expected.total) <= 128TOL
    @test d.velocity_time_offset == d.magnetic_time_offset == 0
    @test d.current_time_offset == -model.last_dt[] / 2
    report = d.last_report
    @test max(report.velocity_residual, report.electric_residual, report.magnetic_residual) <= TOL
    @test max(report.gauss, report.continuity, report.magnetic_divergence) <= 256eps()
    @test report.delta_kinetic + report.delta_field == report.energy_change == sum(report.defects)
    @test report.defects[3] == report.raw_work - report.current_work != 0
    for name in (:particle_work, :raw_work, :current_work, :delta_kinetic, :delta_field)
        @test abs(getproperty(report, name) - getproperty(expected.last_report, name)) <= 128TOL
    end
end

@testset "Charged seam crossings, changed pencils and synchronous continuation" begin
    grid, alternate = pencils(), pencils(; layout = (1, RANKS))
    model = charged(grid)
    serial = seed!(
        ImplicitEMPICStepper(
            FourierGrid(SIZE, LENGTHS),
            CIC(),
            population();
            mobile = MOBILITY,
            OPTIONS...,
        ),
    )
    init!(model, model.owners)
    init!(serial, serial.owners)
    @test length(model.owners[1].weight) == (RANK == 0 ? 2 : 0)
    @test length(model.work.z) == 6length(parent(model.fields.rho_n)) + (RANK == 0 ? 9 : 0)
    @testset "The direct midpoint gather preserves mobile rows on empty and busy ranks" begin
        moving = model.owners[MOBILITY]
        groups = (model.fields.E, model.fields.B)
        context = EXT._PENCIL_IMPLICIT_CONTEXT
        expected = EXT._pencil_gather(groups, model, moving, context)
        dest = (model.work.Ep, model.work.Bp)
        gather!() = EXT._pencil_gather_fields(
            groups,
            moving,
            grid,
            model._layout,
            context,
            model.shape,
            Val(false);
            destination = dest,
        )
        @test gather!() === dest
        for f = 1:2, c = 1:3
            @test dest[f][c] == vcat([part[c] for part in expected[f]]...)
        end
        # A bad length on one rank must fail collectively before that
        # rank writes any of its otherwise valid components.
        if RANK == 0
            fill!(dest[1][1], NaN)
            pop!(dest[2][3])
        end
        failure =
            RANK == 0 ? "implicit force count differs" : "stencil gather failed on another rank"
        @test_throws failure gather!()
        if RANK == 0
            @test all(isnan, dest[1][1])
            push!(dest[2][3], 0)
        end
        @test gather!() === dest
    end
    h = 3 / 8
    step!(model, model.owners, h)
    step!(serial, serial.owners, h)
    @test MPI.Allreduce(Int(RANK != 0 && 101 in model.owners[1].id), +, COMM) == 1
    compare(model, serial)
    before = state(model)
    # The measured correction work is nonzero. Giving the two currents
    # identical values, or changing that copy by one small term on just
    # one rank, passes their separate bounds but cannot give both works.
    raw = map(parent, model.fields.Jraw)
    original = map(copy, raw)
    foreach(copyto!, raw, map(parent, model.fields.J))
    @test_throws "common midpoint" implicit_em_diagnostics(model)
    RANK == 1 && (raw[1][1] = nextfloat(raw[1][1]))
    @test_throws "common midpoint" step!(model, model.owners, h)
    @test !model.busy
    foreach(copyto!, raw, original)
    @test state(model) == before
    @test step!(model, model.owners, 0) === model
    @test_throws message(1, "configuration differs") step!(
        model,
        model.owners,
        RANK == 1 ? h : h / 2,
    )
    @test_throws message(1, "population Vector") step!(model, RANK == 1 ? () : model.owners, h)
    # A replacement on one pencil can share all particle arrays. Reject
    # before publication would leave the original object with stale data.
    owner = first(model.owners)
    if RANK == 1
        model.owners[1] = ParticleSet{3,Float64}(
            owner.x,
            owner.v,
            owner.weight,
            owner.id,
            owner.tag,
            owner.q,
            owner.m,
        )
    end
    @test_throws message(1, "population identity") implicit_em_diagnostics(model)
    @test_throws message(1, "population identity") step!(model, model.owners, h)
    model.owners[1] = owner
    @test state(model) == before && !model.busy
    # The report was generated for the actual grid and cannot be reused
    # after a local edit to the last current or the charge endpoints.
    rho = parent(model.fields.rho_np1)
    cached = rho[1]
    RANK == 1 && (rho[1] += 1)
    @test_throws "charge differs" implicit_em_diagnostics(model)
    rho[1] = cached
    @test state(model) == before
    if RANK == 0
        model.owners[3].x[2][1] += 1 / 32
    end
    @test_throws message(0, "positions changed") step!(model, model.owners, h)
    if RANK == 0
        model.owners[3].x[2][1] -= 1 / 32
    end
    @test state(model) == before
    shared_directory() do dir
        path = save_mpi_checkpoint(dir, model)
        previous = read(path)
        RANK == 1 && (model.owners[1] = deepcopy(owner))
        @test_throws message(1, "population identity") save_mpi_checkpoint(dir, model)
        @test_throws message(1, "population identity") load_mpi_checkpoint!(model, dir)
        model.owners[1] = owner
        @test read(path) == previous && state(model) == before && !model.busy
        same, changed = charged(grid; empty = true), charged(alternate; empty = true)
        @test load_mpi_checkpoint!(same, dir) === same
        @test state(same) == before
        @test_throws "owned_ranges" load_mpi_checkpoint!(changed, dir)
        @test load_mpi_checkpoint!(changed, dir; repartition = true) === changed
        compare(changed, serial)
        step!(serial, serial.owners, 1 / 8)
        for next in (model, same, changed)
            step!(next, next.owners, 1 / 8)
            @test (next.time[], next.step[], next.last_dt[]) == (1 / 2, 2, 1 / 8)
            compare(next, serial)
        end
        @test state(model) == state(same)
        prior = state(model)
        # Change a report in the checksummed manifest, keeping its bytes and
        # checksum consistent. The independent work and counter gates still act.
        intact = RANK == 0 ? read(path) : nothing
        if RANK == 0
            change_manifest(path) do record
                report = merge(record.last_report, (; linear_iterations = 0))
                merge(record, (; last_report = report))
            end
        end
        MPI.Barrier(COMM)
        @test_throws "counters differ" load_mpi_checkpoint!(model, dir)
        @test state(model) == prior
        MPI.Barrier(COMM)
        # The last interval cannot advance any represented time to 2^55.
        # Both public and report clocks agree, even on a different layout.
        if RANK == 0
            write(path, intact)
            change_manifest(path) do record
                clock = (time = 2.0^55, step = 2)
                report = merge(record.last_report, clock)
                merge(record, clock, (; last_report = report))
            end
        end
        MPI.Barrier(COMM)
        changed_before = state(changed)
        @test_throws "clock cannot follow" load_mpi_checkpoint!(changed, dir; repartition = true)
        @test state(changed) == changed_before
        MPI.Barrier(COMM)
        RANK == 0 && write(path, intact)
        MPI.Barrier(COMM)
        if RANK == 0
            manifest = saved_manifest(path)
            file = joinpath(dir, manifest.generation, manifest.rank_files[1])
            open(io -> write(io, UInt8(1)), file, "a")
        end
        MPI.Barrier(COMM)
        @test_throws message(0, "checksum") load_mpi_checkpoint!(model, dir)
        @test state(model) == prior
    end
end

@testset "Collective admission and failed nonlinear solve" begin
    grid = pencils()
    @test_throws message(1, "configuration differs") charged(grid; max_linear = RANK == 1 ? 8 : 16)
    model = charged(grid; max_newton = 1)
    init!(model, model.owners)
    before = state(model)
    @test_throws ImplicitEMConvergenceError step!(model, model.owners, 3 / 8)
    @test state(model) == before
    @test step!(model, model.owners, 0) === model
    @test state(model) == before
    # Only rank zero has markers. A non-finite lifted orbit there must
    # reject the initial residual on all ranks and release the model.
    fast = charged(grid)
    if RANK == 0
        fast.owners[1].v[1][1] = floatmax(Float64)
    end
    init!(fast, fast.owners)
    start = state(fast)
    @test_throws "initial_domain" step!(fast, fast.owners, 2)
    @test state(fast) == start
    @test step!(fast, fast.owners, 0) === fast
end

@testset "Exact current fallback after a remote rounding failure" begin
    # Send the small term and the negative charge from the last rank.
    # Another node on the opposite corner has an unambiguous contribution.
    # All ranks must switch to full replay for an out-of-range row, but
    # cancellation inside the certified range needs only one exact node.
    grid = distributed_fourier_grid(SIZE, Float64.(SIZE); process_grid = (RANKS, 1))
    model = distributed_implicit_empic(grid, ParticleSet{3,Float64}[]; OPTIONS...)
    outputs = model.fields.J
    context = "pencil rounding test"
    components, bg = (0, 1, 2), (0.0, 0.0, 0.0)
    for (tail, expected_count) in ((1.0, 0), (2.0^-80, 1), (2.0^-160, prod(SIZE)))
        plus = ParticleSet{3,Float64}(RANK == 0 ? 2 : Int(RANK == RANKS - 1); q = 1, m = 1)
        minus = ParticleSet{3,Float64}(Int(RANK == RANKS - 1); q = -1, m = 1)
        for ps in (plus, minus), x in ps.x
            fill!(x, 0.0)
        end
        if RANK == 0
            plus.weight .= (1.0, 0.5)
            for d = 1:3
                plus.x[d][2] = SIDE - 1
            end
        elseif RANK == RANKS - 1
            plus.weight[1], minus.weight[1] = tail, 1.0
        end
        species = [plus, minus]
        for ps in species
            fill!(ps.v[1], 1.0)
            fill!(ps.v[2], -0.5)
        end
        pending = similar(first(outputs), Bool)
        fill!(parent(pending), false)
        resolved = EXT._pencil_certified_moments!(
            outputs,
            Returns(1),
            species,
            grid,
            model._layout,
            components,
            bg,
            (big(1) // big(1),),
            CIC(),
            Val(:periodic),
            COMM,
            context;
            pending,
        )
        @test resolved == iszero(expected_count)
        @test MPI.Allreduce(count(parent(pending)), +, COMM) == expected_count
        foreach(a -> fill!(parent(a), NaN), outputs)
        EXT._pencil_deposit_moments!(
            outputs,
            species,
            grid,
            model._layout,
            bg,
            components,
            CIC(),
            context,
        )
        for (a, factor) in zip(outputs, (1.0, 1.0, -0.5))
            err = largest_error(a) do cell
                v = all(iszero, cell) ? tail : all(==(SIDE - 1), cell) ? 0.5 : 0.0
                return factor * v
            end
            @test iszero(err)
        end
    end
end

@testset "Remote replay resolves opposite rounding ties in $T" for T in (Float32, Float64)
    # On each end pencil three particles have weights equal to the cell
    # volume. The two signs of the half-ulp term must round differently
    # after the tiny positive term. The third current cancels exactly.
    g = distributed_fourier_grid(SIZE, T.(SIZE .* (0.5, 0.75, 2)); process_grid = (RANKS, 1))
    layout = EXT._pencil_particle_layout(g)
    out = ntuple(_ -> distributed_field(g), 4)
    tail, half = T(2)^(-precision(T) - 90), eps(T) / 2
    rows = RANK == 0 ? ((1, -1, 1), (tail, tail, 0)) : RANK == RANKS - 1 ? ((half, -half, -1),) : ()
    ps = ParticleSet{3,T}(2length(rows); q = 1, m = 1)
    fill!(ps.weight, T(0.75))
    for (i, v) in enumerate(rows), j = 0:1
        p = 2i - j
        ps.x[2][p] = j * (SIDE - 1) * g.dx[2]
        for c = 1:3
            ps.v[c][p] = v[c]
        end
    end
    background = T.((-3, 0, 0, 0))
    EXT._pencil_deposit_moments!(
        out,
        [ps],
        g,
        layout,
        background,
        (0, 1, 2, 3),
        CIC(),
        "distributed ties",
    )
    for (a, offset, value) in zip(out, background, (0, nextfloat(one(T)), -1, 0))
        expected(cell) = cell[1] == cell[3] == 0 && cell[2] in (0, SIDE - 1) ? value : offset
        @test iszero(largest_error(expected, a))
    end
end

@testset "A small resolved displacement sets the longitudinal current in $T" for T in
                                                                                 (Float32, Float64)
    # A plane of moving unit markers starts at y = 0. At the shortest
    # steps only its gain at y = 1 survives rounding the charge densities.
    # Use that represented increment, including its subnormal rounding.
    n = (9, 9, 9)
    g = distributed_fourier_grid(n, T.(n); process_grid = (RANKS, 1))
    cells = CartesianIndices((n[1], n[3]))
    mine = (RANK+1):RANKS:length(cells)
    weak = T === Float32 ? (T(2.0^-60), T(2.0^-80)) : (T(2.0^-500), T(2.0^-560))
    for (h, speed) in ((32floatmin(T), T(1e-5)), weak)
        species = [ParticleSet{3,T}(length(mine); q, m = 1) for q in (1, -1)]
        for (p, i) in enumerate(mine)
            for ps in species
                ps.x[1][p], ps.x[3][p] = Tuple(cells[i]) .- 1
            end
            species[1].v[2][p] = speed
            species[2].x[2][p] = 2
        end
        st = distributed_implicit_empic(g, species; mobile = [true, false], c = 2)
        init!(st, species)
        step!(st, species, h)
        rate = (h * speed) / h
        # Each nonzero Fourier mode of dJ/dy equals the negative charge
        # rate in that mode. Its uniform current comes from the raw deposit.
        function current(cell)
            y = cell[2] - 1
            wave = sum(m -> sinpi(2m * y / n[2]) / m, 1:(n[2]÷2))
            return T(Float64(speed) / n[2] - Float64(rate) * wave / pi)
        end
        @test largest_error(current, st.fields.J[2]) <= 64eps(T) * rate
        @test st.last_report.continuity <= 256eps(T)
    end
    # The moving y plane also sees an independent, much larger x
    # current at y = 4. Its charge is unchanged after rounding. Neither
    # the stationary charge nor the transverse current sets the scale
    # of the represented change at y = 1.
    fast, large = T === Float32 ? (T(2.0^-100), T(2.0^55)) : (T(2.0^-996), T(2.0^84))
    for implicit in (true, false),
        (h, speed, weight) in
        ((fast, one(T), large), (32floatmin(T), T(1e-5), zero(T)), (weak..., zero(T)))
        # The large mass keeps the explicit kick below the drift resolution.
        mass = ldexp(one(T), T === Float32 ? 70 : 130)
        species = [ParticleSet{3,T}(length(mine); q, m = mass) for q in (1, -1, 1, -1)]
        for (p, i) in enumerate(mine)
            for (s, ps) in enumerate(species)
                ps.x[1][p], ps.x[3][p] = Tuple(cells[i]) .- 1
                ps.x[2][p] = 2(s - 1)
                s > 2 && (ps.weight[p] = weight)
            end
            species[1].v[2][p] = speed
            species[3].v[1][p] = 1
        end
        mobile = [true, false, true, false]
        fields = if implicit
            st = distributed_implicit_empic(g, species; mobile, c = 2)
            init!(st, species)
            step!(st, species, h)
            st.fields
        else
            explicit = distributed_empic(g, species; mobile, c = 2, grid_dc = :project)
            init_empic!(explicit, species)
            step_empic!(explicit, species, h)
        end
        change = maximum(abs, parent(fields.rho_np1) .- parent(fields.rho_n))
        @test MPI.Allreduce(change, max, COMM) == h * speed
        rate = (h * speed) / h
        err = largest_error(fields.J[2]) do cell
            wave = sum(m -> sinpi(2m * (cell[2] - 1) / n[2]) / m, 1:(n[2]÷2))
            T(Float64(speed) / n[2] - Float64(rate) * wave / pi)
        end
        @test err <= 64eps(T) * rate
    end

    # A large delta divided by a large wave number must also leave
    # enough FFT range for an independent, subnormal transverse input.
    dx, amplitude = T === Float32 ? (T(2.0^-60), T(2.0^80)) : (T(2.0^-500), T(2.0^800))
    small = distributed_fourier_grid(n, T.(n) .* dx; process_grid = (RANKS, 1))
    model = distributed_empic(small, ParticleSet{3,T}[]; c = 1, grid_dc = :project)
    shape(cell) = cell[2] == 0 ? 1 : cell[2] == 1 ? -1 : 0
    tiny(cell) = 16nextfloat(zero(T)) * shape(cell)
    fill_cells!(cell -> amplitude * shape(cell), model.rho_np1)
    fill_cells!(tiny, model._Jraw[1])
    EXT._pencil_empic_constraint!(
        model,
        model.J,
        model._Jraw,
        model.rho_n,
        model.rho_np1,
        dx / 16,
        Val(true),
        "current scale",
    )
    @test largest_error(tiny, model.J[1]) <= 2nextfloat(zero(T))

    # Even for zero density change, an unscaled 1/(h*kmin) would overflow.
    wide = distributed_fourier_grid(n, T.(32 .* n); process_grid = (RANKS, 1))
    empty = ParticleSet{3,T}[]
    vacuum = distributed_implicit_empic(wide, empty)
    init!(vacuum, empty)
    step!(vacuum, empty, 2floatmin(T))
    @test vacuum.time[] == 2floatmin(T)
    @test all(a -> all(iszero, parent(a)), vacuum.fields.J)
end

@testset "Direct and routed midpoint forces with fixed rows between mobile species" begin
    grid = distributed_fourier_grid(SIZE, Float64.(SIZE); process_grid = (RANKS, 1))
    probe = distributed_implicit_empic(grid, ParticleSet{3,Float64}[]; OPTIONS...)
    partition = first(probe._layout.by_rank)
    axis = findfirst(r -> length(r) <= SIDE - 2, partition)
    @test axis !== nothing
    # On the opening owner, a CIC anchor at the preceding periodic
    # node fits the halo. An anchor beyond its upper edge does not.
    for (cross, half) in ((false, -1 / 4), (true, Float64(last(partition[axis])) + 1 / 4))
        p = [ParticleSet{3,Float64}(Int(RANK == 0); q, m = 1) for q in (-1, 2, 1, -2)]
        for (s, ps) in enumerate(p)
            foreach(x -> fill!(x, 0.0), ps.x)
            s in (1, 3) && fill!(ps.v[axis], 2half)
            fill!(ps.id, typemax(UInt64))
            fill!(ps.tag, typemax(UInt32))
        end
        st = distributed_implicit_empic(grid, p; OPTIONS..., mobile = [true, false, true, false])
        init!(st, p)
        @test EXT._implicit_nearby(st, p)
        trial = deepcopy(p)
        for s in (1, 3)
            fill!(trial[s].x[axis], mod(half, SIDE))
        end
        @test MPI.Allreduce(Int(EXT._implicit_nearby(st, trial)), min, COMM) == Int(!cross)
        step!(st, p, 1.0)
        @test all(a -> all(iszero, parent(a)), fields(st.fields))
        for (s, ps) in enumerate(p)
            @test MPI.Allreduce(length(ps.id), +, COMM) == 1
            speed = s in (1, 3) ? 2half : 0.0
            @test all(==(mod(speed, SIDE)), ps.x[axis])
            @test all(==(speed), ps.v[axis])
            @test all(==(typemax(UInt64)), ps.id)
            @test all(==(typemax(UInt32)), ps.tag)
        end
    end
end

@testset "Pencils route and restore reduced turns in $T" for T in (Float32, Float64)
    grid = distributed_fourier_grid(SIZE, T.(SIZE); process_grid = (RANKS, 1))
    alternate = distributed_fourier_grid(SIZE, T.(SIZE); process_grid = (1, RANKS))
    function make(g, reduce_turns; empty = true)
        ps = turn_pairs(T, SIDE; empty = empty || RANK != 0)
        st = distributed_implicit_empic(g, ps; reduce_turns)
        return init!(st, ps)
    end
    @test_throws message(1, "configuration differs") make(grid, RANK == 1)
    @test_throws message(1, "must be Boolean") make(grid, RANK == 1 ? 1 : true)

    h = turn_interval(T)
    model = make(grid, true; empty = false)
    step!(model, model.owners, h)
    check_turn_positions(model, SIDE, 1)
    for ps in model.owners
        @test MPI.Allreduce(length(ps.id), +, COMM) == 2
        @test MPI.Allreduce(Int(RANK != 0 && 2 in ps.id), +, COMM) == 1
    end
    current = model.fields.Jraw
    @test largest_error(i -> turn_current(T, SIDE, i), current[1]) == 0
    @test all(iszero, parent(current[2])) && all(iszero, parent(current[3]))
    before = state(model)
    legacy = make(grid, false)
    step!(legacy, legacy.owners, T(1 / 8))
    prior = state(legacy)
    shared_directory() do dir
        path = save_mpi_checkpoint(dir, legacy)
        @test saved_manifest(path).schema == 1
        @test_throws "checkpoint schema" load_mpi_checkpoint!(model, dir)
        @test state(model) == before
        old = make(grid, false)
        load_mpi_checkpoint!(old, dir)
        @test state(old) == prior
    end
    shared_directory() do dir
        path = save_mpi_checkpoint(dir, model)
        @test saved_manifest(path).schema == 2
        @test_throws "checkpoint schema" load_mpi_checkpoint!(legacy, dir)
        @test state(legacy) == prior
        same, changed = make(grid, true), make(alternate, true)
        load_mpi_checkpoint!(same, dir)
        @test state(same) == before
        load_mpi_checkpoint!(changed, dir; repartition = true)
        check_turn_positions(changed, SIDE, 1)
        for st in (model, same, changed)
            step!(st, st.owners, h)
            check_turn_positions(st, SIDE, 2)
        end
        @test state(same) == state(model)
    end
end

@testset "Pencil component forcing with 16 coincident pairs per cell" begin
    for T in (Float32, Float64), reduced in (false, true)
        g = distributed_fourier_grid(SIZE, T.(SIZE); process_grid = (RANKS, 1))
        tol = max(T(1e-11), 128eps(T))
        function make(policy; empty = false)
            cells = CartesianIndices(SIZE)
            mine = RANK+1:RANKS:(empty ? 0 : 16length(cells))
            ps = [ParticleSet{3,T}(length(mine); q, m = 1) for q in (-1, 1)]
            for p in ps
                for (j, i) in enumerate(mine), d = 1:3
                    p.x[d][j] = cells[mod1(i, length(cells))][d] - 1
                end
                p.id .= mine
                p.weight .= T(1 / 16)
            end
            model = distributed_implicit_empic(
                g,
                ps;
                c = C,
                reduce_turns = reduced,
                component_forcing = policy,
                nonlinear_atol = tol,
                nonlinear_rtol = 0,
            )
            fill!(parent(model.fields.E[2]), 1)
            return init!(model, ps)
        end
        @test_throws message(1, "configuration differs") make(RANK == 1; empty = true)
        @test_throws message(1, "must be Boolean") make(RANK == 1 ? 1 : false; empty = true)
        model = make(true)
        step!(model, model.owners, one(T))
        r = model.last_report
        @test r.newton_iterations > 0
        @test max(r.velocity_residual, r.electric_residual, r.magnetic_residual) <=
              r.tolerance ==
              tol
        @test maximum(abs, parent(model.fields.E[2]) .- 1 / 3) <= 4tol
        @test maximum(abs, parent(model.fields.J[2]) .- 2 / 3) <= 4tol
        for p in model.owners
            @test maximum(abs, p.v[2] .- 2p.q / 3; init = zero(T)) <= 4tol
            @test MPI.Allreduce(length(p.weight), +, COMM) == 16prod(SIZE)
        end
        for work in (r.delta_kinetic, -r.delta_field, r.particle_work, r.raw_work, r.current_work)
            @test abs(Float64(work) / prod(SIZE) - 4 / 9) <= 32tol
        end
        shared_directory() do dir
            before = state(model)
            path = save_mpi_checkpoint(dir, model)
            @test saved_manifest(path).schema == 3 + reduced
            old = make(false; empty = true)
            @test_throws "checkpoint schema" load_mpi_checkpoint!(old, dir)
            same = make(true; empty = true)
            load_mpi_checkpoint!(same, dir)
            @test state(same) == before
            step!(model, model.owners, T(1 / 8))
            step!(same, same.owners, T(1 / 8))
            @test state(model) == state(same)
        end
    end
end

@testset "Separated pencil Maxwell scales in $T" for T in (Float32, Float64)
    n = (3, 5, 5)
    grid = distributed_fourier_grid(n, T.(n); process_grid = (2, RANKS ÷ 2))
    build(ps; kwargs...) = distributed_implicit_empic(grid, ps; kwargs...)
    check_vacuum_scales(T, build, RANK == 0)
end

@testset "Matched wide stencils through pencil migration in $T" for T in (Float32, Float64)
    grid, alternate = pencils(T), pencils(T; layout = (1, RANKS))
    tolerance = max(T(TOL), 128eps(T))
    options = (
        c = C,
        mobile = MOBILITY,
        component_forcing = true,
        reduce_turns = true,
        nonlinear_rtol = 0,
        nonlinear_atol = tolerance,
    )
    function build(g, shape; empty = false, extra...)
        mine = population(T; empty = empty || RANK != 0)
        return seed!(distributed_implicit_empic(g, mine; options..., shape, extra...))
    end
    @test_throws message(1, "configuration differs") build(grid, RANK == 1 ? PCS() : TSC())
    @test_throws message(1, "distributed PIC shape") build(grid, RANK == 1 ? NGP() : TSC())
    for (i, shape) in enumerate((TSC(), PCS()))
        st = build(grid, shape)
        serial = seed!(
            ImplicitEMPICStepper(FourierGrid(SIZE, T.(LENGTHS)), shape, population(T); options...),
        )
        init!(st, st.owners)
        init!(serial, serial.owners)
        function check(stepper)
            if T === Float64
                compare(stepper, serial)
            else
                for (pencil, expected) in zip(fields(stepper.fields), fields(serial.fields))
                    @test largest_error(expected, pencil) <= 256eps(T)
                end
                for (mine, expected) in zip(stepper.owners, serial.owners)
                    @test MPI.Allreduce(length(mine.id), +, COMM) == length(expected.id)
                    for (k, id) in enumerate(mine.id)
                        j = only(findall(==(id), expected.id))
                        @test mine.tag[k] == expected.tag[j]
                        @test mine.weight[k] == expected.weight[j]
                        for (a, b) in zip((mine.x..., mine.v...), (expected.x..., expected.v...))
                            @test abs(a[k] - b[j]) <= 256eps(T)
                        end
                    end
                end
            end
            report = stepper.last_report
            @test max(report.gauss, report.continuity, report.magnetic_divergence) <= 256eps(T)
            @test max(
                report.velocity_residual,
                report.electric_residual,
                report.magnetic_residual,
            ) <= tolerance
            @test sum(report.defects) == report.energy_change
        end
        # The y displacement spans more than two cells, sending the
        # trial and the accepted endpoint across the periodic seam.
        h = T(3 / 8)
        step!(serial, serial.owners, h)
        step!(st, st.owners, h)
        check(st)
        @test MPI.Allreduce(Int(RANK != 0 && 101 in st.owners[1].id), +, COMM) == 1
        shared_directory() do dir
            before = state(st)
            path = save_mpi_checkpoint(dir, st)
            @test saved_manifest(path).schema == 4 + 4i
            wrong = build(grid, i == 1 ? PCS() : TSC(); empty = true)
            untouched = state(wrong)
            @test_throws "checkpoint schema" load_mpi_checkpoint!(wrong, dir)
            @test state(wrong) == untouched
            same, moved = build(grid, shape; empty = true), build(alternate, shape; empty = true)
            load_mpi_checkpoint!(same, dir)
            @test state(same) == before
            load_mpi_checkpoint!(moved, dir; repartition = true)
            check(moved)
            step!(serial, serial.owners, T(1 / 8))
            for next in (st, same, moved)
                step!(next, next.owners, T(1 / 8))
                check(next)
            end
            @test state(same) == state(st)
        end
        failed = build(grid, shape; max_newton = 1)
        init!(failed, failed.owners)
        prior = state(failed)
        @test_throws ImplicitEMConvergenceError step!(failed, failed.owners, h)
        @test state(failed) == prior
        @test step!(failed, failed.owners, 0) === failed
    end
end

@testset "Out-of-range private pencil sources in $T" for T in (Float32, Float64)
    grid = pencils(T)
    for shape in (CIC(), TSC(), PCS())
        # dx = 1/2. One coincident pair at the origin starts neutral.
        # Moving by two cells separates the largest stencil weights, so the
        # charge overflows on one pencil. Two whole turns overflow J instead.
        for charge in (true, false)
            ps = [ParticleSet{3,T}(Int(RANK == 0); q, m = 1) for q in (1, -1)]
            for p in ps
                fill!(p.weight, T(0.75) * floatmax(T))
            end
            fill!(ps[1].v[1], charge ? T(1 / 8) : one(T))
            st = distributed_implicit_empic(grid, ps; shape, mobile = [true, false])
            init!(st, ps)
            before = state(st)
            failure = try
                step!(st, ps, charge ? T(8) : T(SIDE))
            catch err
                err isa ImplicitEMConvergenceError || rethrow()
                err
            end
            @test failure.reason === :initial_domain
            @test failure.cause.ex.reason === (charge ? :charge_range : :current_range)
            @test failure.residual_evaluations == 1 && !st.busy
            @test state(st) == before
            fill!(ps[1].v[1], zero(T))
            step!(st, ps, one(T))
            @test st.step[] == 1 && iszero(st.last_report.energy_change)
        end

        # The current is constant along x, so Jx has no longitudinal part.
        # The full directional derivative probe overflows at y=z=0. The
        # first retry is finite and must be evaluated on every pencil.
        ps = [ParticleSet{3,T}(RANK == 0 ? SIDE : 0; q, m = 1) for q in (1, -1)]
        center = shape isa CIC ? 1 : shape isa TSC ? 3 / 4 : 2 / 3
        epsilon = sqrt(eps(T)) / sqrt(T(SIDE))
        for p in ps, i in eachindex(p.weight)
            p.x[1][i] = T((i - 3 / 4) / 2)
            p.weight[i] = floatmax(T) / 8 / T(center^2) * (1 - T(3 / 8) * epsilon)
        end
        fill!(ps[1].v[1], one(T))
        st = distributed_implicit_empic(grid, ps; shape, mobile = [true, false], max_jv_shrink = 1)
        init!(st, ps)
        before = state(st)
        HybridPlasmaPIC._implicit_em_stage!(st, ps, 2floatmin(T))
        w = st.work
        HybridPlasmaPIC._implicit_pic_residual!(w.residual, st, w.z)
        A = HybridPlasmaPIC._ImplicitHybridJacobian(st)
        fill!(A.scale, one(T))
        direction = zero(w.z)
        direction[1:length(ps[1].weight)] .= one(T)
        HybridPlasmaPIC._implicit_pic_jv!(w.action, A, direction)
        @test w.residual_evaluations == 3
        @test all(isfinite, w.action)
        @test state(st) == before
    end
end

@testset "A uniform one-quantum pencil field accelerates a tracer in $T" for T in (Float32, Float64)
    grid = pencils(T)
    for shape in (CIC(), TSC(), PCS()), drift in (false, true)
        tiny = nextfloat(zero(T))
        p = ParticleSet{3,T}(Int(RANK == 0); q = 1, m = tiny)
        fill!(p.weight, zero(T))
        if drift
            fill!(p.x[2], T(3 / 4))
            fill!(p.v[2], T(7))
        end
        st = distributed_implicit_empic(
            grid,
            [p];
            shape,
            c = 1,
            nonlinear_atol = 16eps(T),
            nonlinear_rtol = 0,
        )
        fill!(parent(st.fields.E[1]), tiny)
        init!(st, [p])
        h = T(1 / 4)
        step!(st, [p], h)
        @test all(==(tiny), parent(st.fields.E[1]))
        @test MPI.Allreduce(length(p.weight), +, COMM) == 1
        @test all(x -> abs(x - h) <= 128eps(T), p.v[1])
        @test all(x -> abs(x - h^2 / 2) <= 128eps(T), p.x[1])
        @test st.last_report.initial_residual > 0
    end
end

@testset "A transverse offset cannot hide a Maxwell pulse in $T" for T in (Float32, Float64)
    function build(n, L, ps; options...)
        grid = distributed_fourier_grid(n, L; process_grid = (2, RANKS ÷ 2))
        return distributed_implicit_empic(grid, ps; options...)
    end
    # After the second transpose y must span all z partitions.
    # Tile the same three-node wave over an odd number of periods.
    n = (3, 3 * (cld(RANKS ÷ 2, 3) | 1), max(5, (RANKS ÷ 2) | 1))
    check_transverse_curls(T, n, build, (a, x) -> fill_cells!(x, a))
    check_midpoint_curls(T, n, build)
    check_amplified_curls(T, n, build)
end

@testset "A constant axial field stays stationary in vacuum in $T" for T in (Float32, Float64)
    n = (7, 11, 3)
    layout = RANKS > 4 ? (RANKS ÷ 2, 2) : (RANKS, 1)
    g = distributed_fourier_grid(n, T.(n); process_grid = layout)
    ps = ParticleSet{3,T}[]
    for magnetic in (false, true)
        st =
            distributed_implicit_empic(g, ps; c = 2, nonlinear_rtol = 0, nonlinear_atol = 128eps(T))
        # For h = 1/4, c = 2 the two curl coefficients differ by four.
        level = T(T === Float32 ? 4608 : 2304) / (magnetic ? 4 : 1)
        seed = magnetic ? st.fields.B[3] : st.fields.E[3]
        fill!(parent(seed), level)
        init!(st, ps)
        step!(st, ps, T(1 / 4))
        @test iszero(st.last_report.initial_residual)
        @test iszero(st.last_report.energy_change)
        @test all(==(level), parent(seed))
        @test all(a -> a === seed || all(iszero, parent(a)), (st.fields.E..., st.fields.B...))

        # A unit step across y pencils is physical, even though each
        # pencil alone can see a constant. The odd trigonometric cardinal
        # derivative differentiates this step without using an FFT.
        base = T(2)^(precision(T) - 4)
        profile(cell) = base + (cell[2] >= 6)
        fill_cells!(profile, seed)
        init!(st, ps)
        HybridPlasmaPIC._implicit_em_stage!(st, ps, T(1 / 4))
        w = st.work
        HybridPlasmaPIC._implicit_pic_residual!(w.residual, st, w.z)
        result = magnetic ? w.curlB : w.curlE
        function slope(cell)
            return sum(6:10) do j
                k = cell[2] - j
                iszero(k) ? 0.0 : (-1)^abs(k) * (pi / 11) / sinpi(k / 11)
            end
        end
        wrapped(a) = PencilArrays.PencilArray(PencilArrays.pencil(g.physical), a)
        @test largest_error(slope, wrapped(result[1])) <= 32eps(T)
        @test maximum(abs, result[2]) <= 32eps(T)
        @test all(iszero, result[3])
        @test iszero(largest_error(profile, wrapped((magnetic ? w.midpoint.B : w.midpoint.E)[3])))
    end
end

@testset "Common substeps of a charged transverse standing wave" begin
    # Each electron plane has offset 1/4 along y. Gathering and then
    # depositing the mode multiplies the response by abs2(G).
    n = (5, 11, 5)
    layout = RANKS > 4 ? (RANKS ÷ 2, 2) : (RANKS, 1)
    g = distributed_fourier_grid(n, Float64.(n); process_grid = layout)
    cells = CartesianIndices(n)
    mine = RANK+1:RANKS:length(cells)
    ps = [ParticleSet{3,Float64}(length(mine); q, m = 1) for q in (-1, 1)]
    for (p, i) in enumerate(mine), s in eachindex(ps)
        for d = 1:3
            ps[s].x[d][p] = cells[i][d] - 1 + (s == 1 && d == 2 ? 1 / 4 : 0)
        end
        ps[s].weight[p], ps[s].id[p] = 1, i
    end
    st = distributed_implicit_empic(g, ps; OPTIONS..., mobile = [true, false], n_sub = 3)
    amplitude = 1 / 8
    k = 2pi / n[2]
    G = 3 / 4 + cis(k) / 4
    omega = sqrt((C * k)^2 + abs2(G))
    wave(y) = amplitude * cis(k * y)
    fill_cells!(cell -> real(wave(cell[2])), st.fields.E[3])
    fill_cells!(cell -> imag(wave(cell[2])), st.fields.E[1])
    init!(st, ps)
    full = 1 / 2
    h = full / st.n_sub
    theta = 2atan(omega * h / 2)
    @test step!(st, ps, full) === st
    s, previous = sin(3theta) / omega, sin(2theta) / omega
    for (f, factor) in (
        (st.fields.E, cos(3theta)),
        (st.fields.B, k * s),
        (st.fields.J, abs2(G) * (s + previous) / 2),
        (st.fields.Jraw, abs2(G) * (s + previous) / 2),
    )
        @test largest_error(cell -> real(wave(cell[2])) * factor, f[3]) <= 32TOL
        @test largest_error(cell -> imag(wave(cell[2])) * factor, f[1]) <= 32TOL
        @test maximum(abs, parent(f[2])) <= 32TOL
    end
    for p in eachindex(ps[1].id)
        y = cells[ps[1].id[p]][2] - 1
        v = complex(ps[1].v[3][p], ps[1].v[1][p])
        @test abs(v + G * wave(y) * s) <= 32TOL
    end
    diagnostics = implicit_em_diagnostics(st)
    r = diagnostics.last_report
    @test r.step == st.step[] == 1
    @test r.time == st.time[] == (h + h) + h
    @test st.last_dt[] == full && r.dt == h && diagnostics.current_time_offset == -h / 2
    work = prod(n) * amplitude^2 * abs2(G) * (s^2 - previous^2) / 2
    for value in (r.delta_kinetic, -r.delta_field, r.particle_work, r.raw_work, r.current_work)
        @test abs(value - work) <= 32TOL
    end
    @test max(r.velocity_residual, r.electric_residual, r.magnetic_residual) <= TOL
    @test max(r.gauss, r.continuity, r.magnetic_divergence) <= 256eps()
    @test r.delta_kinetic + r.delta_field == r.energy_change == sum(r.defects)
end

@testset "A common schedule retains exactly the last substep" begin
    g = pencils()
    schedule = (n_sub = 3, shape = PCS(), reduce_turns = true, component_forcing = true)
    for invalid in (0, -1, true, 1.5, big(typemax(Int)) + 1)
        @test_throws "n_sub" charged(g; n_sub = invalid)
    end
    @test_throws message(1, "configuration differs") charged(g; n_sub = RANK == 1 ? 2 : 3)
    st = charged(g; schedule...)
    reference = charged(g; schedule..., n_sub = 1)
    for model in (st, reference)
        init!(model, model.owners)
    end
    # A positive macro interval with an unresolved half substep fails.
    opening = state(st)
    @test_throws ArgumentError step!(st, st.owners, 4floatmin(Float64))
    @test_throws "substep half interval" step!(
        st,
        st.owners,
        prevfloat(BigFloat(6floatmin(Float64))),
    )
    limit = 6floatmin(Float64)
    uneven = RANK == 1 ? prevfloat(BigFloat(limit)) : BigFloat(limit)
    @test_throws message(1, "substep half interval") step!(st, st.owners, uneven)
    @test state(st) == opening && !st.busy
    full = 3 / 8
    step!(st, st.owners, full)
    for _ = 1:st.n_sub
        step!(reference, reference.owners, full / st.n_sub)
    end
    physical(m) = contents(map(parent, fields(m.fields)), m.owners, m.time[], m.source_bindings)
    @test physical(st) == physical(reference)
    @test st.last_report.dt == full / st.n_sub
    for name in fieldnames(typeof(st.last_report))
        name === :step && continue
        @test isequal(getfield(st.last_report, name), getfield(reference.last_report, name))
    end
    before = state(st)
    @test step!(st, st.owners, 0) === st && state(st) == before
    shared_directory() do dir
        path = save_mpi_checkpoint(dir, st)
        manifest = saved_manifest(path)
        @test manifest.schema == 24 && manifest.configuration.n_sub == st.n_sub
        @test manifest.configuration.projection === :transverse_lines_v1
        intact = RANK == 0 ? read(path) : nothing
        for mode in (:unknown, :omitted)
            if RANK == 0
                write(path, intact)
                change_manifest(path) do saved
                    config = saved.configuration
                    wrong = if mode == :omitted
                        Base.structdiff(config, (; projection = nothing))
                    else
                        merge(config, (; projection = :unknown))
                    end
                    merge(saved, (; configuration = wrong))
                end
            end
            MPI.Barrier(COMM)
            # An old manifest alone cannot switch the projection on new rank files.
            @test_throws ArgumentError load_mpi_checkpoint!(st, dir)
            @test state(st) == before && !st._legacy_projection && !st.busy
            MPI.Barrier(COMM)
        end
        RANK == 0 && write(path, intact)
        MPI.Barrier(COMM)
        other = charged(g; schedule..., n_sub = 2, empty = true)
        @test_throws "configuration" load_mpi_checkpoint!(other, dir)
        @test_throws "schema" load_mpi_checkpoint!(reference, dir)
        restored = charged(g; schedule..., empty = true)
        restored.time[] = NaN
        restored.step[] = -1
        load_mpi_checkpoint!(restored, dir)
        @test state(restored) == before
        changed = charged(pencils(; layout = (1, RANKS)); schedule..., empty = true)
        load_mpi_checkpoint!(changed, dir; repartition = true)
        @test changed.time[] == st.time[] && changed.last_report.dt == full / st.n_sub
        for m in (st, restored, changed)
            step!(m, m.owners, 1 / 8)
        end
        @test state(restored) == state(st)
        delta = implicit_em_diagnostics(changed).total - implicit_em_diagnostics(st).total
        @test abs(delta) <= 128TOL
        prior = state(restored)
        if RANK == 0
            change_manifest(path) do record
                time = nextfloat(record.time)
                report = merge(record.last_report, (; time))
                merge(record, (; time, last_report = report))
            end
        end
        MPI.Barrier(COMM)
        @test_throws "substep history" load_mpi_checkpoint!(restored, dir)
        @test state(restored) == prior && !restored.busy
    end
end

@testset "A failed second substep preserves the earlier publication in $T" for T in
                                                                               (Float32, Float64)
    # A weightless tracer sees a uniform electric field but excites no
    # current. The first fast interval raises its speed from 1.25 to 2.75.
    # Only the second opening guess overflows the native lift on its owner.
    n = (5, 5, 5)
    layout = RANKS > 4 ? (RANKS ÷ 2, 2) : (RANKS, 1)
    g = distributed_fourier_grid(n, T.(n); process_grid = layout)
    function tracer(cycles)
        ps = [ParticleSet{3,T}(Int(RANK == 0); q = 1, m = 1)]
        fill!(ps[1].weight, zero(T))
        fill!(ps[1].v[2], T(1.25))
        st = distributed_implicit_empic(g, ps; c = 1 / 8, n_sub = cycles)
        fill!(parent(st.fields.E[2]), floatmin(T))
        init!(st, ps)
        return st
    end
    full = T(3 / 4) * floatmax(T)
    reference = tracer(1)
    for h in (T(1 / 4), T(1 / 4), full / 2)
        step!(reference, reference.owners, h)
    end
    @test MPI.Allreduce(length(reference.owners[1].weight), +, COMM) == 1
    @test all(v -> v ≈ T(2.75), reference.owners[1].v[2])
    @test_throws "initial_domain" step!(reference, reference.owners, full / 2)
    st = tracer(2)
    step!(st, st.owners, T(1 / 2))
    before = state(st)
    report = st.last_report
    @test_throws "initial_domain" step!(st, st.owners, full)
    @test state(st) == before && st.last_report === report && !st.busy
    @test step!(st, st.owners, zero(T)) === st && state(st) == before
    @test step!(st, st.owners, T(1 / 2)) === st && st.step[] == 2
end

@testset "Projection order survives a second generation and resets on initialization" begin
    g = pencils()
    for n_sub in (1, 2)
        build() = distributed_implicit_empic(g, ParticleSet{3,Float64}[]; n_sub, c = 2)
        saved, copy1, copy2 = build(), build(), build()
        fill_cells!(i -> cospi(2i[2] / SIDE), saved.fields.E[3])
        init!(saved, saved.owners)
        saved._legacy_projection = true
        step!(saved, saved.owners, 1 / 8)
        shared_directory() do dir
            for (source, target) in ((saved, copy1), (copy1, copy2))
                path = save_mpi_checkpoint(dir, source)
                @test !haskey(saved_manifest(path).configuration, :projection)
                @test load_mpi_checkpoint!(target, dir) === target
                @test target._legacy_projection && state(source) == state(target)
            end
            for m in (saved, copy1, copy2)
                step!(m, m.owners, 1 / 4)
            end
            @test state(saved) == state(copy1) == state(copy2)
            init!(copy1, copy1.owners)
            @test !copy1._legacy_projection
            path = save_mpi_checkpoint(dir, copy1)
            @test saved_manifest(path).configuration.projection === :transverse_lines_v1
            @test load_mpi_checkpoint!(copy2, dir) === copy2
            @test state(copy1) == state(copy2)
        end
    end
end

@testset "The common clock advances on each substep in $T" for T in (Float32, Float64)
    ps = ParticleSet{3,T}[]
    g = pencils(T)
    build(n_sub) = distributed_implicit_empic(g, ps; n_sub)
    for cycles in (3, 6, 10)
        st = build(cycles)
        init!(st, ps)
        step!(st, ps, one(T))
        expected = zero(T)
        for _ = 1:cycles
            expected += one(T) / cycles
        end
        @test st.time[] == expected && st.last_dt[] == one(T)
        @test st.last_report.dt == one(T) / cycles && st.step[] == 1
        @test step!(st, ps, zero(T)) === st
    end
    # A putative first interval cannot land one spacing above 1.5.
    # The three exact final additions of 1/8 cannot hide this gap.
    st = build(3)
    init!(st, ps)
    step!(st, ps, T(1.5))
    step!(st, ps, T(3 / 8))
    @test st.time[] == T(1.875)
    before = state(st)
    shared_directory() do dir
        path = save_mpi_checkpoint(dir, st)
        valid = RANK == 0 ? read(path) : nothing
        time = nextfloat(st.time[])
        report = st.last_report
        values = map(k -> k === :time ? time : getfield(report, k), fieldnames(typeof(report)))
        st.time[], st.last_report = time, typeof(report)(values...)
        damaged = state(st)
        @test_throws "substep history" implicit_em_diagnostics(st)
        @test_throws "substep history" step!(st, ps, zero(T))
        @test_throws "substep history" save_mpi_checkpoint(dir, st)
        @test state(st) == damaged && !st.busy
        @test load_mpi_checkpoint!(st, dir) === st
        @test state(st) == before
        MPI.Barrier(COMM)
        if RANK == 0
            @test read(path) == valid
            change_manifest(path) do record
                merge(record, (; time, last_report = merge(record.last_report, (; time))))
            end
        end
        MPI.Barrier(COMM)
        @test_throws "substep history" load_mpi_checkpoint!(st, dir)
        @test state(st) == before && !st.busy
    end
    # Starting one unit below a power of two, the first addition reaches
    # the power exactly. The next tie rounds back to the same clock.
    st = build(2)
    init!(st, ps)
    step!(st, ps, T(2)^precision(T) - one(T))
    before = state(st)
    @test_throws "clock cannot reach" step!(st, ps, T(2))
    @test state(st) == before && !st.busy
    large = build(typemax(Int))
    init!(large, ps)
    @test_throws "clock cannot reach" step!(large, ps, one(T))
    @test iszero(large.step[]) && !large.busy
end

@testset "Axial vacuum rows and a transverse pencil jump in $T" for T in (Float32, Float64)
    n = (5, 9, 5)
    layout = RANKS > 4 ? (RANKS ÷ 2, 2) : (RANKS, 1)
    g = distributed_fourier_grid(n, T.(n); process_grid = layout)
    st = distributed_implicit_empic(g, ParticleSet{3,T}[]; c = 2)
    st.work.h = T(1 / 4)
    inverse = HybridPlasmaPIC._implicit_pic_right_preconditioner(st)
    cells = CartesianIndices(st._layout.by_rank[st._layout.rank])
    m = length(cells)
    weak = T(2)^-(T === Float32 ? 50 : 100)
    for offset in (0, 3m)
        prefix = 2 + RANK
        src = fill(zero(T), prefix + 6m)
        src[1:prefix] .= RANK + 1
        for (i, I) in enumerate(cells)
            src[prefix+offset+m+i] = T(sinpi(2I[2] / n[2]) + 0.5) / 2
            src[prefix+4m-offset+i] = weak
        end
        @test HybridPlasmaPIC.mul!(similar(src), inverse, src) == src
        # The transverse input shares the y dependence of the two
        # preceding rows. Its curl drives B_x while the y rows stay fixed.
        for (i, I) in enumerate(cells)
            src[prefix+2m+i] = T(cospi(2I[2] / n[2])) / 8
        end
        out = HybridPlasmaPIC.mul!(similar(src), inverse, src)
        @test out[1:prefix] == src[1:prefix]
        for d in (1, 4)
            indices = (prefix+d*m+1):(prefix+(d+1)*m)
            @test out[indices] == src[indices]
        end
        @test MPI.Allreduce(maximum(abs, out[prefix+3m+1:prefix+4m]), max, COMM) > 1e-3
        # A strong repeated line must not overshadow a weak transverse
        # field through roundoff in local or distributed transforms.
        bare = zeros(T, length(src))
        band = (prefix+2m+1):(prefix+3m)
        bare[band] .= weak .* src[band]
        src[band] .= bare[band]
        reference = HybridPlasmaPIC.mul!(similar(bare), inverse, bare)
        response = HybridPlasmaPIC.mul!(similar(src), inverse, src)
        for d in (0, 2, 3, 5)
            indices = (prefix+d*m+1):(prefix+(d+1)*m)
            @test response[indices] == reference[indices]
        end
    end

    # E_x is constant on each rank but jumps across a y ownership seam.
    RANKS == 1 && continue
    stop = minimum(owned -> last(owned[2]), st._layout.by_rank)
    @test 0 < stop < n[2]
    src = zeros(T, 6m)
    for (i, I) in enumerate(cells)
        src[i] = I[2] <= stop
    end
    out = HybridPlasmaPIC.mul!(similar(src), inverse, src)
    @test MPI.Allreduce(maximum(abs, out[5m+1:6m]), max, COMM) > 1e-3
end

@testset "Pencil inverse keeps Maxwell polarizations independent in $T" for T in (Float32, Float64)
    n = (5, 9, 5)
    layout = RANKS > 4 ? (RANKS ÷ 2, 2) : (RANKS, 1)
    weak = T(2)^-(T === Float32 ? 50 : 100)
    for c in (T(2), T(2)^(T === Float32 ? 28 : 57))
        g = distributed_fourier_grid(n, T.(n); process_grid = layout)
        st = distributed_implicit_empic(g, ParticleSet{3,T}[]; c)
        st.work.h = T(1 / 4)
        inverse = HybridPlasmaPIC._implicit_pic_right_preconditioner(st)
        cells = CartesianIndices(st._layout.by_rank[st._layout.rank])
        m = length(cells)
        for d = 1:3
            t, r = mod1(d + 1, 3), mod1(d + 2, 3)
            rhs, isolated = zeros(T, 6m), zeros(T, 6m)
            a = π * c / (4n[d])
            gain = c * a / (1 + a^2)
            for (i, I) in enumerate(cells)
                phase = 2I[d] / n[d]
                rhs[(t-1)*m+i] = T(sinpi(phase))
                isolated[(t+2)*m+i] = weak * T(cospi(phase))
            end
            result = HybridPlasmaPIC.mul!(similar(rhs), inverse, rhs + isolated)
            control = HybridPlasmaPIC.mul!(similar(rhs), inverse, isolated)
            for j in (r - 1, t + 2)
                range = j*m+1:(j+1)*m
                @test result[range] == control[range]
            end
            err = maximum(enumerate(cells)) do (i, I)
                abs(result[(r-1)*m+i] + weak * gain * sinpi(2I[d] / n[d]))
            end
            @test MPI.Allreduce(err, max, COMM) <= 64eps(T) * weak * max(1, gain)
        end
    end
end
