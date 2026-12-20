using HybridPlasmaPIC, MPI, Test
import PencilArrays
import PencilFFTs

# Ranks hold tiles of the same grid, so every operator must give the serial result
# up to the rounding of its transposed transforms.
function _mho_owned(op, values)
    field = distributed_field(op)
    view = PencilArrays.global_view(field)
    for I in CartesianIndices(view)
        view[I] = values[I]
    end
    return field
end

function _mho_error(field, expected, comm)
    view = PencilArrays.global_view(field)
    worst = maximum(I -> abs(view[I] - expected[I]), CartesianIndices(view))
    return MPI.Allreduce(worst, MPI.MAX, comm)
end

_mho_close(fields, expected, comm) =
    all(zip(fields, expected)) do (field, values)
        _mho_error(field, values, comm) <= 256 * eps() * max(1, maximum(abs, values))
    end

# Exact ideal, stored and assembly work of the face penalty on one side, over all ranks.
function _mho_penalty_work(op, B, raw, assembled, targets, speed, x)
    ext = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICPencilFFTSExt)
    Q = Rational{BigInt}
    b, r, value = (map(PencilArrays.global_view, a) for a in (B, raw, assembled))
    z = zero(Q)
    return ext._pencil_exact_sum(op.comm, "Test", "owned", "total", (z, z, z), (a, c) -> a .+ c) do
        ideal, stored, assembly = z, z, z
        weight = prod(Q, op.dx) / 2
        for c = 2:3, I in CartesianIndices(Base.tail(axes(b[c])))
            field = Q(b[c][x, I])
            exact = -Q(speed) * (field - Q(targets[c-1])) / (Q(op.dx[1]) / 2)
            rounded = Q(HybridPlasmaPIC._from_exact(Float64, exact))
            ideal += weight * field * exact
            stored += weight * field * rounded
            assembly += weight * field * (Q(value[c][x, I]) - Q(r[c][x, I]) - rounded)
        end
        (ideal, stored, assembly)
    end
end

# A generic field that excites every transverse mode and is not symmetric in x.
_mho_wave(n, c) = [
    cos(1.7 * c + 0.9 * I[1] + sum(d -> (d + 0.3) * I[d]^2, 2:length(n))) / 4 for
    I in CartesianIndices(n)
]

@testset "Distributed mixed Hall stage matches the serial operators" begin
    comm = MPI.COMM_WORLD
    for n in ((9, 8), (9, 8, 4))
        D = length(n)
        L = ntuple(d -> d + 1.0, D)
        serial, op = MixedShockOperators(n, L), distributed_mixed_shock_operators(n, L; comm)
        vector() = ntuple(_ -> zeros(n), 3)
        owned() = ntuple(_ -> distributed_field(op), 3)
        B, flow = ntuple(c -> _mho_wave(n, c), 3), ntuple(c -> _mho_wave(n, c + 3), 3)
        scalar = 1 .+ _mho_wave(n, 7)
        pressure = 1 .+ _mho_wave(n, 8)
        local_B, local_flow = map(a -> _mho_owned(op, a), B), map(a -> _mho_owned(op, a), flow)
        local_scalar, local_pressure = _mho_owned(op, scalar), _mho_owned(op, pressure)

        gradient, local_gradient = vector()[1:D], owned()[1:D]
        mixed_gradient!(gradient, scalar, serial)
        mixed_gradient!(local_gradient, local_scalar, op)
        @test _mho_close(local_gradient, gradient, comm)
        curl, local_curl = vector(), owned()
        mixed_curl!(curl, B, serial)
        mixed_curl!(local_curl, local_B, op)
        @test _mho_close(local_curl, curl, comm)
        row, local_row = zeros(n), distributed_field(op)
        mixed_divergence!(row, B, serial)
        mixed_divergence!(local_row, local_B, op)
        @test _mho_close((local_row,), (row,), comm)
        for axis = 1:D
            mixed_derivative_transpose!(row, scalar, serial, axis)
            mixed_derivative_transpose!(local_row, local_scalar, op, axis)
            @test _mho_close((local_row,), (row,), comm)
        end

        targets, speeds = ((0.25, 0.125), (-0.25, 0.0625)), (0.5, 0.25)
        for (closure, options, local_options) in (
            (IsothermalElectrons(0.2), (;), (;)),
            (EvolvingElectrons(5 / 3), (; pressure), (; pressure = local_pressure)),
        )
            physics = HybridModel(closure)
            rate, local_rate = vector(), owned()
            work = MixedHallWorkspace(serial)
            report = mixed_hall_rhs!(rate, B, scalar, flow, physics, serial, work; options...)
            inputs = (local_B, local_scalar, local_flow, physics, op)
            hall = distributed_mixed_hall_workspace(op)
            result = mixed_hall_rhs!(local_rate, inputs..., hall; local_options...)
            @test _mho_close(local_rate, rate, comm) && _mho_close(result.E, report.E, comm)
            for name in (:magnetic_power, :current_work, :outward_poynting)
                expected = Float64(getproperty(report.budget, name))
                @test isapprox(Float64(getproperty(result.budget, name)), expected; rtol = 1e-12)
            end

            # The penalty acts on the tangential rows of the two faces only.
            for (side, x) in enumerate((1, n[1])), c = 2:3
                face = view(rate[c], x, ntuple(_ -> :, D - 1)...)
                field = view(B[c], x, ntuple(_ -> :, D - 1)...)
                face .-= speeds[side] .* (field .- targets[side][c-1]) ./ (serial.dx[1] / 2)
            end
            sat = distributed_mixed_hall_sat_workspace(op; targets, sat_speeds = speeds)
            result = mixed_hall_rhs!(local_rate, inputs..., sat; local_options...)
            @test _mho_close(local_rate, rate, comm)
            recomputed =
                mixed_magnetic_rate_budget(local_B, result.hall.E, result.hall.J, local_rate, op)
            @test recomputed.magnetic_power == result.budget.magnetic_power
            budget, raw = result.budget, result.hall.rate
            for (side, x) in enumerate((1, n[1]))
                names = (:ideal_sat_work, :sat_work, :assembly_work)
                stored = map(name -> getproperty(budget, name)[side], names)
                inputs_at = (local_B, raw, local_rate, targets[side], speeds[side], x)
                @test _mho_penalty_work(op, inputs_at...) == stored
            end
        end

        # Fields near the end of the number range are scaled before their transform.
        huge = map(a -> _mho_owned(op, ldexp.(a, 1018)), B)
        mixed_curl!(local_curl, huge, op)
        foreach(a -> parent(a) .= ldexp.(parent(a), -1018), local_curl)
        @test _mho_close(local_curl, curl, comm)

        # A bad value on one rank stops all of them before any output changes.
        before = map(a -> copy(parent(a)), local_curl)
        MPI.Comm_rank(comm) == 1 && (parent(local_B[2])[1] = NaN)
        @test_throws Union{ArgumentError,ErrorException} mixed_curl!(local_curl, local_B, op)
        @test map(parent, local_curl) == before
    end
end

# Local failures travel inside the next reduction or exact sum. The rank that failed keeps
# its own error, and every other rank stops at the same point.
@testset "Distributed mixed Hall deferred failures" begin
    ext = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICPencilFFTSExt)
    comm = MPI.COMM_WORLD
    op = distributed_mixed_shock_operators((9, 8), (1.0, 1.0); comm)
    rank, last_rank = MPI.Comm_rank(comm), MPI.Comm_size(comm) - 1
    origin = rank == last_rank
    failure = origin ? DomainError(rank, "local") : nothing
    expected = origin ? DomainError : "failed on another rank"
    largest(failed, value) = ext._mixed_pencil_reduce(failed, (value, -1.0), op, "Stage", "values")
    total(f) = ext._pencil_exact_sum(f, comm, "Sum", "terms", "total", (0 // 1, 0 // 1), .+)

    @test largest(nothing, Float64(rank)) === (Float64(last_rank), -1.0)
    @test_throws expected largest(failure, 1.0)
    @test_throws ArgumentError largest(nothing, origin ? NaN : 1.0)
    @test total(() -> (rank // 1, 1 // 3)) == (sum(0:last_rank), (last_rank + 1) // 3)
    @test_throws expected total(() -> origin ? throw(failure) : (1 // 1, 0 // 1))
    value, failed = ext._mixed_pencil_attempt(() -> 2, nothing, 0)
    @test value === 2 && failed === nothing
    value, failed = ext._mixed_pencil_attempt(() -> throw(DomainError(1)), nothing, 0)
    @test value === 0 && failed isa DomainError
    # Work after a failure does not run and cannot replace it.
    @test ext._mixed_pencil_defer(() -> error("second"), failed) === failed
end

@testset "Pencil extension methods are unambiguous" begin
    ext = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICPencilFFTSExt)
    @test isempty(detect_ambiguities(ext))
end

@testset "Distributed mixed Hall products outside the normal range" begin
    comm, n, L = MPI.COMM_WORLD, (9, 8), (2.0, 3.0)
    serial, op = MixedShockOperators(n, L), distributed_mixed_shock_operators(n, L; comm)
    tiny = sqrt(floatmin(Float64)) / 1024
    physics = HybridModel(IsothermalElectrons(0.0))
    out = ntuple(_ -> distributed_field(op), 3)
    foreach(a -> fill!(parent(a), 1.0), out)
    function rate!(B, ui)
        owned(v) = map(a -> _mho_owned(op, a), v)
        work = distributed_mixed_hall_workspace(op)
        return mixed_hall_rhs!(out, owned(B), _mho_owned(op, ones(n)), owned(ui), physics, op, work)
    end
    flow = (fill(tiny, n), zeros(n), zeros(n))
    @test_throws "underflows" rate!((zeros(n), zeros(n), fill(tiny, n)), flow)
    @test all(a -> all(isone, parent(a)), out)
    # Only the rank that owns the first row holds a normal field component. The others
    # must still accept the step.
    B = (ones(n), zeros(n), fill(tiny, n))
    flow[3][:, 1] .= 1 / 8
    rate = ntuple(_ -> zeros(n), 3)
    expected = mixed_hall_rhs!(rate, B, ones(n), flow, physics, serial, MixedHallWorkspace(serial))
    report = rate!(B, flow)
    @test maximum(abs, expected.E[2]) == 1 / 8
    @test _mho_close(report.E, expected.E, comm) && _mho_close(out, rate, comm)
end

@testset "Distributed mixed Hall projection recovers a known field" begin
    # The feasible wave and the removed correction of the serial projection test.
    comm, nx = MPI.COMM_WORLD, 9
    n, L = (nx, 4, 4), (nx - 1.0, 2.0 * pi, 2.0 * pi)
    op = distributed_mixed_shock_operators(n, L; comm)
    target, input = ntuple(_ -> zeros(n), 3), ntuple(_ -> zeros(n), 3)
    sine = (0.0, 1.0, 0.0, -1.0)
    for I in CartesianIndices(n)
        x, y, z = Tuple(I)
        wave = sine[mod1(y + z - 1, 4)] / 8
        target[2][I] = 1 < x < nx ? wave : 0.0
        target[3][I] = -target[2][I]
        input[1][I] = 1 / 16
        input[2][I] = target[2][I] + (x == nx ? -wave : wave)
        input[3][I] = target[3][I] + (x == nx ? 3wave : wave)
    end
    local_input = map(a -> _mho_owned(op, a), input)
    local_target = map(a -> _mho_owned(op, a), target)
    out, work = map(similar, local_input), distributed_mixed_hall_projection_workspace(op)
    report = project_mixed_field!(out, local_input, op, work)
    @test report.solve.equation.passed && report.solve.constraints.passed
    @test report.work_passed && report.energy_passed
    @test all(c -> _mho_error(out[c], target[c], comm) <= 128eps(), 1:3)
    power = project_mixed_rate!(out, local_input, local_target, op, work)
    @test power.work_passed
    @test all(c -> _mho_error(out[c], target[c], comm) <= 128eps(), 1:3)
end

# The last grid has fewer z cells than the first process-grid dimension at eight ranks.
@testset "Distributed mixed Hall projection matches the serial one" begin
    comm = MPI.COMM_WORLD
    for n in ((65, 16), (17, 8, 6), (9, 8, 2))
        L = ntuple(d -> d == 1 ? (n[1] - 1) / 8 : Float64(d), length(n))
        serial, op = MixedShockOperators(n, L), distributed_mixed_shock_operators(n, L; comm)
        input = ntuple(c -> _mho_wave(n, c), 3)
        expected = map(similar, input)
        project_mixed_field!(expected, input, serial, MixedHallProjectionWorkspace(serial))
        owned = map(a -> _mho_owned(op, a), input)
        out, work = map(similar, owned), distributed_mixed_hall_projection_workspace(op)
        project_mixed_field!(out, owned, op, work)
        @test all(c -> _mho_error(out[c], expected[c], comm) <= 256eps(), 1:3)
        zeros_out = map(a -> fill!(similar(a), 0.0), out)
        project_mixed_field!(out, zeros_out, op, work)
        @test all(a -> all(iszero, parent(a)), out)
    end
end
