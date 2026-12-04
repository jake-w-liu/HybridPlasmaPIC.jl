using HybridPlasmaPIC, MPI, Test
import PencilArrays
import PencilFFTs

# A rejected call keeps ArgumentError on `origin`, peers receive the stage
# ErrorException, and every rank reaches the following collective.
function _staggered_failure(f, origin, comm)
    rank = MPI.Comm_rank(comm)
    caught = try
        f()
        nothing
    catch err
        err
    end
    @test caught isa (rank == origin ? ArgumentError : ErrorException)
    @test MPI.Allreduce(1, +, comm) == MPI.Comm_size(comm)
end

# Fill a rank-owned field from a function of zero-based global logical indices.
function _staggered_fill!(field, value)
    view = PencilArrays.global_view(field)
    for I in CartesianIndices(view)
        view[I] = value(Tuple(I) .- 1)
    end
    return field
end

# Communicator-wide maximum of |field - expected| against Float64 expectations.
function _staggered_error(field, expected, comm)
    view = PencilArrays.global_view(field)
    local_error = 0.0
    for I in CartesianIndices(view)
        local_error = max(local_error, abs(Float64(view[I]) - expected(Tuple(I) .- 1)))
    end
    return MPI.Allreduce(local_error, MPI.MAX, comm)
end

_staggered_zero(i) = 0.0

# Band-limited analytic field: one sine per axis at the highest mode with
# |m| < n/2, evaluated at zero-based index i plus s half cells.
_staggered_mode(n) = (n - 1) ÷ 2
_staggered_amplitude(d) = (1.0, 0.75, 0.5)[d]
_staggered_phase(d) = (0.3, -1.1, 2.0)[d]

function _staggered_wave(n, i, s)
    value = 0.0
    for d = 1:3
        angle = 2pi * _staggered_mode(n[d]) * (i[d] + s[d] / 2) / n[d] + _staggered_phase(d)
        value += _staggered_amplitude(d) * sin(angle)
    end
    return value
end

function _staggered_wave_derivative(n, L, axis, i, s)
    m = _staggered_mode(n[axis])
    k = 2pi * m / Float64(L[axis])
    angle = 2pi * m * (i[axis] + s[axis] / 2) / n[axis] + _staggered_phase(axis)
    return _staggered_amplitude(axis) * k * cos(angle)
end

# Remove the even-axis Nyquist component of a gathered array along `axis`:
# c = (1/n) sum_k f_k (-1)^(k-1), then f_i - c (-1)^(i-1) on every line.
function _staggered_remove_nyquist(values, axis)
    result = Float64.(values)
    n = size(values, axis)
    iseven(n) || return result
    alternate(k) = iseven(k - 1) ? 1.0 : -1.0
    for X in CartesianIndices(values)
        t = Tuple(X)
        amplitude = 0.0
        for k = 1:n
            Y = CartesianIndex(ntuple(c -> c == axis ? k : t[c], 3))
            amplitude += alternate(k) * Float64(values[Y])
        end
        result[X] -= alternate(t[axis]) * amplitude / n
    end
    return result
end

# Independent dense DFT reference: no FFT library or shared multiplier helper.
# Signed modes are evaluated at x + s/2 cells; a shifted even axis drops its
# Nyquist mode and the derivative (axis > 0) uses the Nyquist-zeroed wavenumber.
function _staggered_dense_reference(values, lengths, axis, shift)
    n = size(values)
    points = collect(CartesianIndices(values))
    signed_mode(K, d) = K[d] - 1 <= n[d] ÷ 2 ? K[d] - 1 : K[d] - 1 - n[d]
    coefficients = ComplexF64[
        sum(
            ComplexF64(values[X]) * cis(-2pi * sum((K[d] - 1) * (X[d] - 1) / n[d] for d = 1:3))
            for X in points
        ) for K in points
    ]
    result = zeros(Float64, n)
    for X in points
        value = 0.0im
        for (i, K) in enumerate(points)
            any(d -> shift[d] != 0 && 2 * signed_mode(K, d) == n[d], 1:3) && continue
            term = coefficients[i]
            if axis != 0
                mode = signed_mode(K, axis)
                2mode == n[axis] && continue
                term *= im * 2pi * mode / Float64(lengths[axis])
            end
            phase = sum(signed_mode(K, d) * (X[d] - 1 + shift[d] / 2) / n[d] for d = 1:3)
            value += term * cis(2pi * phase)
        end
        result[X] = real(value) / length(values)
    end
    return result
end

# Compare a published output with the dense reference on rank 0 (test-only gather).
function _staggered_dense_check(out, full_field, lengths, axis, shift, rank)
    full_out = PencilArrays.gather(out)
    if rank == 0
        dense = _staggered_dense_reference(full_field, lengths, axis, shift)
        tolerance = 4096eps(eltype(full_out))
        @test isapprox(full_out, dense; atol = tolerance, rtol = tolerance)
    end
end

function _staggered_invalid_shift(invalid)
    invalid == :range && return (2, 0, 0)
    invalid == :length && return (1, 0)
    invalid == :type && return (1.0, 0, 0)
    invalid == :container && return [1, 0, 0]
    return (1, 0, 0)
end

@testset "Distributed half-cell shift and staggered derivative" begin
    ensure_mpi_initialized!()
    comm = MPI.COMM_WORLD
    rank, ranks = MPI.Comm_rank(comm), MPI.Comm_size(comm)
    shifts = vec([(a, b, c) for a = -1:1, b = -1:1, c = -1:1])
    derivative_shifts = ((0, 0, 0), (1, 0, 0), (0, -1, 0), (0, 0, 1), (1, -1, 1), (-1, 1, 0))
    invalid_cases = (:range, :length, :type, :container, :axis, :nan, :workspace)
    # The operators are precision-generic, so Float64 runs both grids: all-even
    # (Nyquist on every axis, collective rejection) and thin mixed-parity with
    # uneven splits (dense DFT reference). Float32 repeats only the thin grid.
    for (T, n) in ((Float64, (8, 6, 4)), (Float64, (5, 4, 3)), (Float32, (5, 4, 3)))
        L = (T(2), T(3), T(5))
        g = distributed_fourier_grid(n, L; comm)
        field, out, reference = distributed_field(g), distributed_field(g), distributed_field(g)
        tolerance = 4096 * Float64(eps(T))
        gains = ntuple(d -> max(1.0, 2pi * (n[d] ÷ 2) / Float64(L[d])), 3)

        # Analytic band-limited values at every half-cell shift.
        _staggered_fill!(field, i -> _staggered_wave(n, i, (0, 0, 0)))
        original = copy(parent(field))
        for s in shifts
            @test staggered_shift!(out, field, g, s) === out
            @test _staggered_error(out, i -> _staggered_wave(n, i, s), comm) <= 2.25tolerance
        end
        for axis = 1:3, s in derivative_shifts
            @test staggered_deriv!(out, field, g, axis, s) === out
            expected = i -> _staggered_wave_derivative(n, L, axis, i, s)
            @test _staggered_error(out, expected, comm) <= 2.25tolerance * gains[axis]
        end
        @test isequal(parent(field), original)

        # A zero shift performs exactly the collocated derivative.
        for axis = 1:3
            deriv!(reference, field, g, axis)
            staggered_deriv!(out, field, g, axis, (0, 0, 0))
            @test parent(out) == parent(reference)
        end

        # Allocating forms and input/output aliasing publish identical values.
        staggered_shift!(out, field, g, (1, -1, 1))
        @test parent(staggered_shift(field, g, (1, -1, 1))) == parent(out)
        copyto!(parent(reference), parent(field))
        @test staggered_shift!(reference, reference, g, (1, -1, 1)) === reference
        @test parent(reference) == parent(out)
        staggered_deriv!(out, field, g, 2, (1, -1, 1))
        @test parent(staggered_deriv(field, g, 2, (1, -1, 1))) == parent(out)
        copyto!(parent(reference), parent(field))
        @test staggered_deriv!(reference, reference, g, 2, (1, -1, 1)) === reference
        @test parent(reference) == parent(out)

        # DC: shifts keep a constant and every staggered derivative vanishes.
        fill!(parent(field), T(3))
        for s in ((1, 0, 0), (0, -1, 0), (0, 0, 1), (-1, 1, -1))
            staggered_shift!(out, field, g, s)
            @test _staggered_error(out, i -> 3.0, comm) <= 3tolerance
            for axis = 1:3
                staggered_deriv!(out, field, g, axis, s)
                @test _staggered_error(out, _staggered_zero, comm) <= 3tolerance * gains[axis]
            end
        end

        # Nyquist: an alternating line vanishes when shifted along its own even
        # axis, is unchanged by shifts along other axes, and has zero derivative.
        for a = 1:3
            iseven(n[a]) || continue
            alternating = i -> iseven(i[a]) ? 1.0 : -1.0
            _staggered_fill!(field, alternating)
            for b = 1:3, sb in (-1, 1)
                s = ntuple(d -> d == b ? sb : 0, 3)
                staggered_shift!(out, field, g, s)
                expected = b == a ? _staggered_zero : alternating
                @test _staggered_error(out, expected, comm) <= tolerance
                for axis = 1:3
                    staggered_deriv!(out, field, g, axis, s)
                    @test _staggered_error(out, _staggered_zero, comm) <= tolerance * gains[axis]
                end
            end
            for axis = 1:3
                staggered_deriv!(out, field, g, axis, (0, 0, 0))
                @test _staggered_error(out, _staggered_zero, comm) <= tolerance * gains[axis]
            end
        end

        # Broadband data containing DC and Nyquist content on every even axis.
        _staggered_fill!(field, i -> sin(0.17 * (i[1] + 1)) + cos(0.31 * (i[2] + 1) * (i[3] + 1)))
        full_field = PencilArrays.gather(field)

        # Round trip: +1 then -1 half cell on one axis returns f for odd n and
        # f minus its Nyquist component along that axis for even n.
        for d = 1:3
            e = ntuple(c -> c == d ? 1 : 0, 3)
            staggered_shift!(out, field, g, e)
            staggered_shift!(out, out, g, (-e[1], -e[2], -e[3]))
            full_out = PencilArrays.gather(out)
            if rank == 0
                expected = _staggered_remove_nyquist(full_field, d)
                @test isapprox(full_out, expected; atol = 4096eps(T), rtol = 4096eps(T))
            end
        end

        # Independent dense DFT reference on the thin grid.
        if n == (5, 4, 3)
            for s in ((1, 0, 0), (0, -1, 0), (1, 1, -1))
                staggered_shift!(out, field, g, s)
                _staggered_dense_check(out, full_field, L, 0, s, rank)
            end
            for (axis, s) in ((1, (0, 0, 1)), (2, (1, -1, 1)), (3, (-1, 0, 0)))
                staggered_deriv!(out, field, g, axis, s)
                _staggered_dense_check(out, full_field, L, axis, s, rank)
            end
        end

        # Collective rejection before any output publication, raised on the
        # broadcast root and on the last rank (all other ranks are peers alike).
        if n == (8, 6, 4)
            origins = unique((0, ranks - 1))
            for origin in origins, operation in (:shift, :derivative), invalid in invalid_cases
                operation == :shift && invalid == :axis && continue
                fill!(parent(field), one(T))
                invalid == :nan && rank == origin && (parent(field)[1] = T(NaN))
                fill!(parent(out), T(7))
                shift = rank == origin ? _staggered_invalid_shift(invalid) : (1, 0, 0)
                output = rank == origin && invalid == :workspace ? g.staging : out
                axis = rank == origin && invalid == :axis ? 4 : 1
                _staggered_failure(origin, comm) do
                    if operation == :shift
                        staggered_shift!(output, field, g, shift)
                    else
                        staggered_deriv!(output, field, g, axis, shift)
                    end
                end
                @test all(==(T(7)), parent(out))
            end
            fill!(parent(field), one(T))
            if ranks > 1
                peer = ranks - 1
                fill!(parent(out), T(7))
                _staggered_failure(peer, comm) do
                    staggered_shift!(out, field, g, rank == peer ? (0, 1, 0) : (1, 0, 0))
                end
                @test all(==(T(7)), parent(out))
                _staggered_failure(peer, comm) do
                    staggered_deriv!(out, field, g, rank == peer ? 2 : 1, (1, 0, 0))
                end
                @test all(==(T(7)), parent(out))
                _staggered_failure(peer, comm) do
                    if rank == peer
                        staggered_deriv!(out, field, g, 1, (0, 0, 0))
                    else
                        staggered_shift!(out, field, g, (0, 0, 0))
                    end
                end
                @test all(==(T(7)), parent(out))
            end
            # The workspace remains usable after every rejection.
            staggered_shift!(out, field, g, (1, 0, -1))
            @test _staggered_error(out, i -> 1.0, comm) <= tolerance
        end
    end
end
