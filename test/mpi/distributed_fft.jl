# Transforms of a 3-D array whose second and third axes are divided between 4 ranks.
using HybridPlasmaPIC, Test, Main.TestSupport
import MPI, PencilArrays, PencilFFTs
import PencilFFTs.Transforms: FFT, FFT!, NoTransform, RFFT

ensure_mpi_initialized!()
const RANK = mpi_comm_rank()
const EXT = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICPencilFFTSExt)
const N = (6, 5, 4) # Five cells go to two ranks as two and three.

# Fill the part of this rank from a function of the zero-based global cell, or compare it.
function fill_cells!(f, field)
    cells = PencilArrays.global_view(field)
    foreach(I -> cells[I] = f(Tuple(I) .- 1), CartesianIndices(cells))
    return field
end
function largest_error(f, field)
    cells = PencilArrays.global_view(field)
    return maximum(I -> abs(cells[I] - f(Tuple(I) .- 1)), CartesianIndices(cells))
end

@testset "A wave has one coefficient at the place of its mode" begin
    # Each axis has another mode, so an exchange of two axes would show.
    wave(cell) = cispi(2 * sum((1, 3, 2) .* cell ./ N))
    coefficient(cell) = cell == (1, 3, 2) ? prod(N) : 0
    # A real transform stores half of the first axis, which leaves out the second half of the
    # cosine. The axis without a transform keeps the values.
    cosine(cell) = cospi(2 * (2cell[1] / N[1] + cell[3] / N[3]))
    half(cell) = (cell[1], cell[3]) == (2, 1) ? N[1] * N[3] / 2 : 0
    for T in (Float32, Float64), (transform, f, transformed, shape) in (
        (FFT(), wave, coefficient, N),
        ((RFFT(), NoTransform(), FFT()), cosine, half, (4, 5, 4)),
    )
        plan = distributed_fft_plan(N; transform, real_type = T)
        input = fill_cells!(f, distributed_fft_input(plan))
        output = distributed_fft_forward!(distributed_fft_output(plan), plan, input)
        @test PencilArrays.size_global(output) == shape
        @test largest_error(transformed, output) <= 8eps(T) * prod(N)
        fill!(parent(input), 0)
        distributed_fft_inverse!(input, plan, output)
        @test largest_error(f, input) <= 8eps(T)
        change = distributed_fft_roundtrip_error(plan, input)
        @test change <= 8eps(T) && allequal(MPI.Allgather(change, MPI.COMM_WORLD))
    end
    # An in-place transform stores its output over its input.
    plan = distributed_fft_plan(N; transform = FFT!(), process_grid = (1, 4))
    fields = distributed_fft_input(plan)
    fill_cells!(wave, first(fields))
    distributed_fft_forward!(fields, plan, fields)
    @test largest_error(coefficient, last(fields)) <= 8eps() * prod(N)
    distributed_fft_inverse!(fields, plan, fields)
    @test largest_error(wave, first(fields)) <= 8eps()
    @test distributed_fft_roundtrip_error(plan, fields) <= 8eps()
end

@testset "The process grid leaves no rank without cells" begin
    grid(n; options...) = size(PencilFFTs.topology(distributed_fft_plan(n; options...).plan))
    @test grid((8, 8, 8)) == (2, 2)
    @test grid((8, 8, 8); process_grid = (4, 1)) == (4, 1)
    @test grid((8, 4, 1)) == (4, 1)
    # The default for 12 ranks is (4, 3). Of (2, 6) and (3, 4), the second is nearer to it.
    @test EXT._fft_process_grid(12, (3, 8), nothing) == (3, 4)
end

@testset "Every rank reports a plan that cannot be built" begin
    plan(n = N; options...) = distributed_fft_plan(n; options...)
    odd_one(value, usual) = RANK == 1 ? value : usual
    check_inputs(
        on_rank(1, "requires exactly three grid sizes, got 2") => () -> plan(odd_one((8, 8), N)),
        "grid sizes must be integers" => () -> plan((8.0, 8, 8)),
        "n[2] must be a positive integer" => () -> plan((8, 0, 8)),
        "grid sizes must be a tuple" => () -> plan([8, 8, 8]),
        "real_type must be Float32 or Float64" => () -> plan(; real_type = BigFloat),
        "three-tuple of Bool" => () -> plan(; periodic = (true, true)),
        "fully periodic 3-D domains" => () -> plan(; periodic = (true, true, false)),
        "one transform or a three-transform tuple" => () -> plan(; transform = (FFT(), FFT())),
        "two positive integers" => () -> plan(; process_grid = (true, 4)),
        "process_grid[1] must be a positive integer" => () -> plan(; process_grid = (0, 4)),
        "must use all 4 MPI ranks" => () -> plan(; process_grid = (3, 1)),
        "produces an empty pencil partition" => () -> plan((8, 8, 3); process_grid = (1, 4)),
        "no distributed FFT process grid for 4 MPI ranks" => () -> plan((8, 1, 8)),
        "invalid input data type for" => () -> plan(; transform = (FFT(), RFFT(), FFT())),
        on_rank(1, "configuration differs between MPI ranks") =>
            () -> plan(; real_type = odd_one(Float32, Float64)),
    )
end

@testset "Exact sums take short and long numbers" begin
    exact_sum(f) = EXT._pencil_exact_sum(f, MPI.COMM_WORLD, "Sum", "term", "total", big(0), +)
    @test exact_sum(() -> big(10)^RANK) == 1111
    # Numbers of more than one megabyte together travel one after the other.
    long = big(2)^(3 * 2^20)
    @test exact_sum(() -> long + RANK) == 4long + 6
    @test_throws on_rank(3, "no term") exact_sum(() -> RANK == 3 ? error("no term") : big(1))
end
