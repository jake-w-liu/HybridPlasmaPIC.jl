using HybridPlasmaPIC, PencilArrays, PencilFFTs, MPI, Test

# This file is included by test_distributed_models_extended.jl after its shared
# helpers (_pencil_fill_mode!, _pencil_boundary).
#
# Independent oracle: on n=(4,4,4), L=(4,4,4) (dx=1), one fixed ion (q=w=1, v=0)
# on every integer node deposits exactly one unit of charge per node. TSC puts
# 1/8, 3/4, 1/8 per axis, and every node receives 1/8+3/4+1/8 = 1 per axis from
# itself and its two neighbours. The exact route adds the background to the exact
# particle sum before one rounding, so "mobile electrons + fixed ions, background
# 0" must reproduce "mobile electrons, background 1" bit for bit, while the ions
# stay bitwise at rest.

const _EMPIC_FIXED_N = (4, 4, 4)
const _EMPIC_FIXED_L = (4.0, 4.0, 4.0)
const _EMPIC_FIXED_IDS = 128

function _empic_fixed_electrons(comm)
    root = MPI.Comm_rank(comm) == 0
    ps = ParticleSet{3,Float64}(root ? 64 : 0; q = -1, m = 1)
    pattern = (1, 0, -1, 0)
    if root
        p = 0
        for k = 0:3, j = 0:3, i = 0:3
            p += 1
            ps.x[1][p] = i + (2 + pattern[i+1]) / 8
            ps.x[2][p] = j + 5 / 8
            ps.x[3][p] = k + 3 / 8
            ps.v[1][p] = pattern[j+1] / 16
            ps.v[2][p] = pattern[k+1] / 32
            ps.v[3][p] = -pattern[i+1] / 16
            ps.weight[p] = 1
            ps.id[p], ps.tag[p] = UInt64(p), UInt32(17 + p)
        end
    end
    return ps
end

function _empic_fixed_ions(comm)
    root = MPI.Comm_rank(comm) == 0
    ps = ParticleSet{3,Float64}(root ? 64 : 0; q = 1, m = 4)
    if root
        p = 0
        for k = 0:3, j = 0:3, i = 0:3
            p += 1
            ps.x[1][p], ps.x[2][p], ps.x[3][p] = i, j, k
            for c = 1:3
                ps.v[c][p] = 0.0
            end
            ps.weight[p] = 1
            ps.id[p], ps.tag[p] = UInt64(64 + p), UInt32(1000 + p)
        end
    end
    return ps
end

_empic_fixed_empty() =
    [ParticleSet{3,Float64}(0; q = -1, m = 1), ParticleSet{3,Float64}(0; q = 1, m = 4)]

# Analytic ion records, columns indexed by id-64: rest positions, +0 velocity,
# unit weight, tag and multiplicity one.
function _empic_fixed_ion_records()
    records = zeros(UInt64, 9, 64)
    p = 0
    for k = 0:3, j = 0:3, i = 0:3
        p += 1
        for (d, value) in enumerate((i, j, k))
            records[d, p] = reinterpret(UInt64, Float64(value))
            records[d+3, p] = reinterpret(UInt64, 0.0)
        end
        records[7, p] = reinterpret(UInt64, 1.0)
        records[8, p] = UInt64(1000 + p)
        records[9, p] = 1
    end
    return records
end

# Global test-only observation: one contributor per field sample and marker ID.
Base.@nospecializeinfer function _empic_fixed_bits(
    @nospecialize(model),
    @nospecialize(species),
    comm,
)
    fields = zeros(UInt64, _EMPIC_FIXED_N..., 11)
    particles = zeros(UInt64, 9, _EMPIC_FIXED_IDS)
    if model !== nothing
        for (c, array) in
            enumerate((model.E..., model.B..., model.J..., model.rho_n, model.rho_np1))
            field = PencilArrays.global_view(array)
            for I in CartesianIndices(field)
                fields[Tuple(I)..., c] = reinterpret(UInt64, field[I])
            end
        end
        for ps in species, (p, id) in enumerate(ps.id)
            for d = 1:3
                particles[d, id] = reinterpret(UInt64, ps.x[d][p])
                particles[d+3, id] = reinterpret(UInt64, ps.v[d][p])
            end
            particles[7, id] = reinterpret(UInt64, ps.weight[p])
            particles[8, id] = UInt64(ps.tag[p])
            particles[9, id] += 1
        end
    end
    return MPI.Allreduce(fields, +, comm), MPI.Allreduce(particles, +, comm)
end

function _empic_fixed_model(
    g,
    species;
    shape,
    relativistic,
    background = 0.0,
    mobile = nothing,
    n_sub = 1,
)
    return distributed_empic(
        g,
        species;
        grid_dc = :project,
        c = 1.0,
        background_charge = background,
        charge_rtol = 0.0,
        shape,
        relativistic,
        mobile,
        n_sub,
    )
end

function _empic_fixed_seed!(model)
    _pencil_fill_mode!(model.E[2], i -> cospi(i[1] / 2) / 16)
    _pencil_fill_mode!(model.B[3], i -> 1 / 8 + sinpi(i[1] / 2) / 16)
    return model
end

# The fixed-ion run must equal the uniform-background run bitwise.
Base.@nospecializeinfer function _empic_fixed_compare(
    @nospecialize(fixed),
    @nospecialize(fixed_species),
    @nospecialize(background),
    @nospecialize(background_species),
    ions,
    comm,
)
    observed = _empic_fixed_bits(fixed, fixed_species, comm)
    reference = _empic_fixed_bits(background, background_species, comm)
    @test observed[1] == reference[1]
    @test observed[2][:, 1:64] == reference[2][:, 1:64]
    @test all(==(1), observed[2][9, 1:64])
    @test all(iszero, reference[2][:, 65:128])
    @test observed[2][:, 65:128] == ions
    @test fixed.step[] == background.step[]
    @test isequal(fixed.time[], background.time[])
    return observed
end

@testset "Actual-pencil EMPIC fixed charge-only populations" begin
    comm = MPI.COMM_WORLD
    rank, nranks = MPI.Comm_rank(comm), MPI.Comm_size(comm)
    half = max(1, nranks ÷ 2)
    ions = _empic_fixed_ion_records()
    ext = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICPencilFFTSExt)
    h = 1 / 8
    # The fixed-row branches (skip priming, copy unmoved midpoints, charge-only
    # deposit, schema-4 records) do not depend on shape or mover, so one TSC +
    # relativistic case covers this lifecycle; the admission testset below steps
    # CIC nonrelativistic fixed rows, and the serial suite runs the full shape x
    # relativistic x mobility product.
    shape, relativistic = TSC(), true
    let
        # Schema 4 records the TSC family schema as its base schema.
        base_schema = 3
        # X, Y and the matching restore share one grid and FFT plan, so every
        # transform sees identical plans; only the source composition differs.
        g = distributed_fourier_grid(_EMPIC_FIXED_N, _EMPIC_FIXED_L; comm)
        xs = [_empic_fixed_electrons(comm), _empic_fixed_ions(comm)]
        X = _empic_fixed_model(g, xs; shape, relativistic, mobile = [true, false])
        ys = [_empic_fixed_electrons(comm)]
        Y = _empic_fixed_model(g, ys; shape, relativistic, background = 1.0)
        @test X.mobile == [true, false] && Y.mobile == [true]
        @test h < maxwell_cfl(X) && maxwell_cfl(X) == maxwell_cfl(Y)
        _empic_fixed_seed!(X)
        _empic_fixed_seed!(Y)
        @test init_empic!(X, xs) === X
        @test init_empic!(Y, ys) === Y
        initial = _empic_fixed_compare(X, xs, Y, ys, ions, comm)
        # One priming step before the save; the step after it takes the primed path.
        step_empic!(X, xs, h)
        step_empic!(Y, ys, h)
        _empic_fixed_compare(X, xs, Y, ys, ions, comm)
        stepped = _empic_fixed_bits(X, xs, comm)
        @test any(!iszero, reinterpret(Float64, stepped[1][:, :, :, 7:9]))
        @test stepped[2][4:6, 1:64] != initial[2][4:6, 1:64]
        @test stepped[2][1:3, 1:64] != initial[2][1:3, 1:64]

        # Fixed rows add no kinetic energy or momentum, also in relativistic mode.
        fixed_diag = electromagnetic_diagnostics(X, xs)
        background_diag = electromagnetic_diagnostics(Y, ys)
        @test fixed_diag.particle_count == 128 && background_diag.particle_count == 64
        @test fixed_diag.particle_charge == 0 && fixed_diag.background_charge == 0
        @test background_diag.particle_charge == -64 && background_diag.background_charge == 64
        @test fixed_diag.physical_neutrality_residual == 0
        @test background_diag.physical_neutrality_residual == 0
        for name in (
            :kinetic,
            :momentum,
            :field,
            :total,
            :gauss_residual_max,
            :continuity_residual_max,
            :max_divB,
        )
            @test isequal(getproperty(fixed_diag, name), getproperty(background_diag, name))
        end

        directory = MPI.bcast(rank == 0 ? mktempdir() : "", 0, comm)
        sub = MPI.Comm_split(comm, rank < half ? 0 : nothing, rank)
        try
            manifest_path = save_mpi_checkpoint(directory, X)
            saved = _empic_fixed_bits(X, xs, comm)
            # Rank zero reports a failed read as a failed check so that every
            # rank still reaches the broadcast.
            schema_ok = false
            if rank == 0
                try
                    record = ext._pencil_empic_manifest(manifest_path, X, nranks)
                    recorded = (
                        record.schema,
                        record.base_schema,
                        record.mobility,
                        record.fixed_population_policy,
                        record.mobile,
                    )
                    reference = (
                        4,
                        base_schema,
                        :fixed_rows_charge_only_v1,
                        :stored_zero_velocity_charge_only_v1,
                        (true, false),
                    )
                    schema_ok = typeof(recorded) === typeof(reference) && recorded == reference
                catch err
                    err isa InterruptException && rethrow()
                    showerror(stderr, err)
                end
            end
            @test MPI.bcast(schema_ok, 0, comm)
            step_empic!(X, xs, h)
            step_empic!(Y, ys, h)
            _empic_fixed_compare(X, xs, Y, ys, ions, comm)
            expected = _empic_fixed_bits(X, xs, comm)

            # Matching-layout restore continues bitwise.
            zs = _empic_fixed_empty()
            Z = _empic_fixed_model(g, zs; shape, relativistic, mobile = [true, false])
            @test load_mpi_checkpoint!(Z, directory) === Z
            @test _empic_fixed_bits(Z, zs, comm) == saved
            @test Z.step[] == 1 && Z.primed[] && Z.time[] == Z.last_dt[] == h
            step_empic!(Z, zs, h)
            @test _empic_fixed_bits(Z, zs, comm) == expected

            # A fixed-row checkpoint does not load into an all-mobile model.
            ws = _empic_fixed_empty()
            W = _empic_fixed_model(g, ws; shape, relativistic)
            @test_throws ArgumentError load_mpi_checkpoint!(W, directory)
            @test !W.initialized[] && W.step[] == 0 && all(ps -> isempty(ps.weight), ws)

            # Repartitioned restore on a smaller communicator.
            R, rs = nothing, nothing
            if rank < half
                rs = _empic_fixed_empty()
                grid = distributed_fourier_grid(_EMPIC_FIXED_N, _EMPIC_FIXED_L; comm = sub)
                R = _empic_fixed_model(grid, rs; shape, relativistic, mobile = [true, false])
                @test load_mpi_checkpoint!(R, directory; repartition = true) === R
            end
            @test _empic_fixed_bits(R, rs, comm) == saved
            R !== nothing && step_empic!(R, rs, h)
            continued = _empic_fixed_bits(R, rs, comm)
            # Fixed ions and all marker metadata are exact; dynamics differ only
            # by the changed FFT layout's roundoff.
            @test continued[2][:, 65:128] == ions
            @test continued[2][7:9, 1:64] == expected[2][7:9, 1:64]
            for (dest, reference) in
                ((continued[1], expected[1]), (continued[2][1:6, 1:64], expected[2][1:6, 1:64]))
                values, oracle = reinterpret(Float64, dest), reinterpret(Float64, reference)
                @test maximum(abs, values .- oracle) <=
                      2048eps(Float64) * max(1, maximum(abs, oracle))
            end
        finally
            MPI.Barrier(comm)
            rank == 0 && rm(directory; recursive = true)
            rank < half && MPI.free(sub)
        end
    end
end

# One interval of two common substeps is two single-rate steps of half its length.
# The second interval changes the fast step, so it also checks the carried half step.
@testset "Actual-pencil EMPIC common substeps: $shape, relativistic = $relativistic" for (
    shape,
    relativistic,
) in (
    (CIC(), false),
    (CIC(), true),
    (TSC(), false),
)
    comm = MPI.COMM_WORLD
    root, ranks = MPI.Comm_rank(comm) == 0, MPI.Comm_size(comm)
    narrow = max(1, ranks ÷ 4)
    grids = map(((narrow, ranks ÷ narrow), (ranks ÷ narrow, narrow))) do process_grid
        distributed_fourier_grid(_EMPIC_FIXED_N, _EMPIC_FIXED_L; comm, process_grid)
    end
    build(grid, species, n_sub) =
        _empic_fixed_model(grid, species; shape, relativistic, background = 1.0, n_sub)
    whole_species, single_species = [_empic_fixed_electrons(comm)], [_empic_fixed_electrons(comm)]
    whole, single = build(grids[1], whole_species, 2), build(grids[1], single_species, 1)
    for (model, species) in ((whole, whole_species), (single, single_species))
        _empic_fixed_seed!(model)
        init_empic!(model, species)
    end
    directory = MPI.bcast(root ? mktempdir() : "", 0, comm)
    try
        observed = map(((1 / 4, 1 / 8), (3 / 16, 3 / 32))) do (interval, fast)
            whole.step[] == 1 && save_mpi_checkpoint(directory, whole)
            step_empic!(whole, whole_species, interval)
            foreach(_ -> step_empic!(single, single_species, fast), 1:2)
            bits = _empic_fixed_bits(whole, whole_species, comm)
            @test bits == _empic_fixed_bits(single, single_species, comm)
            @test whole.time[] == single.time[] && 2whole.step[] == single.step[]
            report = electromagnetic_diagnostics(whole, whole_species)
            @test (report.n_sub, report.last_dt, report.last_sub_dt) == (2, interval, fast)
            return bits
        end
        saved, expected = observed
        owners() = [ParticleSet{3,Float64}(0; q = -1, m = 1)]
        @test_throws ArgumentError load_mpi_checkpoint!(build(grids[1], owners(), 1), directory)
        for (grid, repartition) in zip(grids, (false, true))
            species = owners()
            restored = build(grid, species, 2)
            @test load_mpi_checkpoint!(restored, directory; repartition) === restored
            @test _empic_fixed_bits(restored, species, comm) == saved
            @test restored.step[] == 1 && restored.time[] == restored.last_dt[] == 1 / 4
            step_empic!(restored, species, 3 / 16)
            continued = _empic_fixed_bits(restored, species, comm)
            if repartition
                # Only the transform layout differs.
                @test continued[2][7:9, :] == expected[2][7:9, :]
                dynamic(bits) = (bits[1], bits[2][1:6, :])
                for (a, b) in zip(dynamic(continued), dynamic(expected))
                    values, oracle = reinterpret(Float64, a), reinterpret(Float64, b)
                    @test maximum(abs, values .- oracle) <=
                          2048eps(Float64) * max(1, maximum(abs, oracle))
                end
            else
                @test continued == expected
            end
        end
    finally
        MPI.Barrier(comm)
        root && rm(directory; recursive = true)
    end
end

Base.@nospecializeinfer function _empic_fixed_reject(@nospecialize(operation), origin::Bool)
    caught = try
        operation()
        nothing
    catch err
        err isa Union{ArgumentError,ErrorException} || rethrow()
        err
    end
    @test caught isa (origin ? ArgumentError : ErrorException)
    if !origin && caught isa ErrorException
        @test occursin("failed on another rank", sprint(showerror, caught))
    end
    return nothing
end

# A light marker starts at rest where Ey is largest and the magnetic field stays zero. Its
# speed rounds below c after the first fast interval and to c in the second, so only the
# later substep fails. The single-rate model shows this. The marker's charge is too small
# to deflect it, because a speed that rounds in several components can stay below c.
@testset "Actual-pencil EMPIC failure in a later substep" begin
    comm = MPI.COMM_WORLD
    g = distributed_fourier_grid(_EMPIC_FIXED_N, _EMPIC_FIXED_L; comm)
    weight, mass = 2.0^-30, 1.5 * 2.0^-34
    function build(n_sub)
        marker = ParticleSet{3,Float64}(MPI.Comm_rank(comm) == 0 ? 1 : 0; q = 1, m = mass)
        foreach((x, start) -> fill!(x, start), marker.x, (2.0, 0.5, 0.5))
        foreach(v -> fill!(v, 0.0), marker.v)
        fill!(marker.weight, weight)
        fill!(marker.id, UInt64(1))
        owners = [_empic_fixed_ions(comm), marker]
        background = -(1 + weight / 64)
        built = _empic_fixed_model(g, owners; shape = CIC(), relativistic = true, background, n_sub)
        _pencil_fill_mode!(built.E[2], i -> cospi(i[1] / 2) / 16)
        init_empic!(built, owners)
        return built, owners
    end

    single, single_species = build(1)
    step_empic!(single, single_species, 1 / 8)
    @test single.step[] == 1
    origin = !isempty(single_species[2].id)
    _empic_fixed_reject(() -> step_empic!(single, single_species, 1 / 8), origin)

    model, species = build(2)
    fields = (model.E..., model.B..., model.J..., model.rho_n, model.rho_np1)
    phase = (model.initialized, model.primed, model.last_dt, model.time, model.step)
    caches = (model._species_scalars, model._population_counts, model.mobile)
    before = _pencil_boundary(fields, species, phase, caches)
    _empic_fixed_reject(() -> step_empic!(model, species, 1 / 4), origin)
    @test isequal(_pencil_boundary(fields, species, phase, caches), before)

    # A shorter interval then gives the same bits as a model that never failed.
    fresh, fresh_species = build(1)
    step_empic!(model, species, 1 / 64)
    foreach(_ -> step_empic!(fresh, fresh_species, 1 / 128), 1:2)
    @test _empic_fixed_bits(model, species, comm) == _empic_fixed_bits(fresh, fresh_species, comm)
    @test model.step[] == 1 && model.time[] == fresh.time[] == 1 / 64
end

@testset "Actual-pencil EMPIC fixed-row admission and rollback" begin
    comm = MPI.COMM_WORLD
    rank, nranks = MPI.Comm_rank(comm), MPI.Comm_size(comm)
    g = distributed_fourier_grid(_EMPIC_FIXED_N, _EMPIC_FIXED_L; comm)
    build(species; mobile = [true, false]) =
        _empic_fixed_model(g, species; shape = CIC(), relativistic = false, mobile)
    species = [_empic_fixed_electrons(comm), _empic_fixed_ions(comm)]
    ions = species[2]

    @test_throws ArgumentError build(species; mobile = [true])
    @test_throws ArgumentError build(species; mobile = [1, 0])
    if nranks > 1
        _empic_fixed_reject(rank != 0) do
            build(species; mobile = rank == 0 ? [true, false] : [true, true])
        end
    end
    rank == 0 && (ions.v[1][1] = 1 / 64)
    _empic_fixed_reject(rank == 0) do
        build(species)
    end
    rank == 0 && (ions.v[1][1] = 0.0)

    model = build(species)
    fields = (model.E..., model.B..., model.J..., model.rho_n, model.rho_np1)
    phase = (model.initialized, model.primed, model.last_dt, model.time, model.step)
    caches = (model._species_scalars, model._population_counts, model.mobile)
    rank == 0 && (ions.v[2][1] = 1 / 64)
    before = _pencil_boundary(fields, species, phase, caches)
    _empic_fixed_reject(rank == 0) do
        init_empic!(model, species)
    end
    @test isequal(_pencil_boundary(fields, species, phase, caches), before)
    @test !model.initialized[]
    rank == 0 && (ions.v[2][1] = 0.0)
    @test init_empic!(model, species) === model

    holder = findfirst(==(UInt64(65)), ions.id)
    origin = holder !== nothing
    origin && (ions.v[3][holder] = -1 / 64)
    before = _pencil_boundary(fields, species, phase, caches)
    _empic_fixed_reject(origin) do
        step_empic!(model, species, 1 / 8)
    end
    @test isequal(_pencil_boundary(fields, species, phase, caches), before)
    @test model.step[] == 0

    # Signed stored zero is admitted and kept bitwise: fixed rows are not kicked.
    # The first step runs both the priming and the kick stage for fixed rows.
    origin && (ions.v[3][holder] = -0.0)
    expected = _empic_fixed_ion_records()
    expected[6, 1] = reinterpret(UInt64, -0.0)
    @test step_empic!(model, species, 1 / 8) === model
    @test model.step[] == 1
    observed = _empic_fixed_bits(model, species, comm)
    @test observed[2][:, 65:128] == expected
    @test all(==(1), observed[2][9, 1:64])
    diagnostics = electromagnetic_diagnostics(model, species)
    @test diagnostics.particle_count == 128 && diagnostics.physical_neutrality_residual == 0

    # Coulomb scattering would move fixed rows; the composition is nonrelativistic,
    # so this CIC model is the one that reaches the mobility rejection.
    caught = try
        distributed_collisional_empic(
            model,
            species;
            dt = 1 / 8,
            coulomb_log = 10.0,
            epsilon0 = 1.0,
            weight_to_number = 1.0,
            collision_seed = UInt64(7),
        )
        nothing
    catch err
        err isa ArgumentError || rethrow()
        err
    end
    @test caught isa ArgumentError
    if caught isa ArgumentError
        @test occursin("all-mobile", sprint(showerror, caught))
    end
end
