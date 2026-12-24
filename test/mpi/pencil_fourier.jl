# Fourier operators on fields that are divided between 4 ranks.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
include("../support/pencil_fields.jl")

const N = (6, 5, 4) # Five cells go to two ranks as two and three.

as_tuple(fields) = fields isa Tuple ? fields : (fields,)

@testset "All operators agree with those of the serial grid" begin
    rng = Xoshiro(0xf0)
    lengths = (3, 5, 7)
    # The largest wave numbers that a first derivative uses, and that the Laplacian squares.
    k, k2 = maximum(2pi .* (2, 2, 1) ./ lengths), sum(abs2, 2pi .* (3, 2, 2) ./ lengths)
    for T in (Float32, Float64)
        serial = FourierGrid(N, T.(lengths))
        g = distributed_fourier_grid(N, T.(lengths))
        ordinary = ntuple(_ -> randn(rng, T, N), 3)
        # One cell of rank 0 is so large that every rank has to scale its part.
        huge = map(copy, ordinary)
        foreach(values -> values[1] = floatmax(T) / 64, huge)
        for values in (ordinary, huge)
            # Only the transforms round differently, relative to the largest value.
            bound = 32eps(T) * maximum(maximum.(abs, values))
            v = map(value -> fill_cells!(value, distributed_field(g)), values)
            scalar, vector = distributed_field(g), ntuple(_ -> distributed_field(g), 3)
            array, arrays = zeros(T, N), ntuple(_ -> zeros(T, N), 3)
            for axis = 1:3
                slope = deriv(v[1], g, axis)
                @test largest_error(deriv(values[1], serial, axis), slope) <= k * bound
            end
            for (operator!, out, input, expected, whole, gain) in (
                (gradient!, vector, v[1], arrays, values[1], k),
                (curl!, vector, v, arrays, values, 2k),
                (divergence!, scalar, v, array, values, 3k),
                (laplacian!, scalar, v[1], array, values[1], k2),
            )
                operator!(out, input, g)
                operator!(expected, whole, serial)
                errors = largest_error.(as_tuple(expected), as_tuple(out))
                @test maximum(errors) <= gain * bound
            end
            # The filters and the projection work in place.
            for (operator!, options) in
                ((exp_filter!, (; α = 1 / 2, p = 1)), (dealias_two_thirds!, (;)))
                field = fill_cells!(values[1], distributed_field(g))
                expected = copy(values[1])
                operator!(field, g; options...)
                operator!(expected, serial; options...)
                @test largest_error(expected, field) <= bound
            end
            expected = map(copy, values)
            project_divfree!(v, g)
            project_divfree!(expected, serial)
            @test maximum(largest_error.(expected, v)) <= bound
        end
    end
end

@testset "Each operator admits a strong wave along a short axis" begin
    # The sum over 120 cells and the wave number k would raise the wave to 30 times the largest
    # number. Only the largest wave number of the short axis tells how far it must be scaled.
    strong = floatmax() / 2
    for axis = 1:3
        lengths = ntuple(d -> d == axis ? 0.003 : 5.0, 3)
        g, k = distributed_fourier_grid(N, lengths), 2pi / lengths[axis]
        phase(cell) = 2pi * cell[axis] / N[axis]
        slope(cell) = -strong * sin(phase(cell))
        wave = fill_cells!(cell -> strong / k * cos(phase(cell)), distributed_field(g))
        curved = fill_cells!(cell -> strong / k^2 * cos(phase(cell)), distributed_field(g))
        out, blank = distributed_field(g), distributed_field(g)
        w = ntuple(_ -> distributed_field(g), 3)
        only_in(c, value, others) = ntuple(d -> d == c ? value : others, 3)
        agrees(expected, field) = largest_error(expected, field) <= 64eps() * strong
        @test agrees(slope, deriv(wave, g, axis))
        @test agrees(slope, staggered_deriv(wave, g, axis, (0, 0, 0)))
        @test agrees(slope, divergence!(out, only_in(axis, wave, blank), g))
        @test agrees(cell -> -strong * cos(phase(cell)), laplacian!(out, curved, g))
        gradient!(w, wave, g)
        @test all(agrees.(only_in(axis, slope, cell -> 0), w))
        curl!(w, only_in(mod1(axis + 1, 3), wave, blank), g)
        @test all(agrees.(only_in(mod1(axis + 2, 3), slope, cell -> 0), w))
    end
end

# The shortest wave along an axis with an even number of cells changes its sign from cell to cell
# and is zero halfway between them.
@testset "Half-cell shifts move other waves and remove the shortest, $T" for T in (Float32, Float64)
    g, modes = distributed_fourier_grid(N, T.((3, 5, 7))), (2, -2, 1)
    phase(I, shift) = 2pi * sum(modes .* (Tuple(I) .- 1 .+ shift ./ 2) ./ N) + 0.3
    at(f, shift) = [f(phase(I, shift)) for I in CartesianIndices(N)]
    shortest = [cospi(I[1]) for I in CartesianIndices(N)]
    on_both = [cospi(I[1] + I[3]) for I in CartesianIndices(N)]
    wave = fill_cells!(at(cos, (0, 0, 0)) .+ shortest .+ on_both, distributed_field(g))
    for shift in ((1, 0, 0), (-1, 1, 0), (1, -1, 1))
        @test largest_error(at(cos, shift), staggered_shift(wave, g, shift)) <= 32eps(T)
        for (axis, k) in enumerate(2pi .* modes ./ (3, 5, 7))
            slope = staggered_deriv(wave, g, axis, shift)
            @test largest_error(-k .* at(sin, shift), slope) <= 128eps(T)
        end
    end
    # Without a shift along the first axis, the shortest wave along this axis alone stays.
    shifted = staggered_shift(wave, g, (0, 0, 1))
    @test largest_error(at(cos, (0, 0, 1)) .+ shortest, shifted) <= 32eps(T)
    @test parent(staggered_deriv(wave, g, 2, (0, 0, 0))) == parent(deriv(wave, g, 2))
    # The output can take the place of the input.
    @test parent(staggered_shift!(wave, wave, g, (0, 0, 1))) == parent(shifted)
end

@testset "A fault on one rank leaves the outputs of all ranks alone" begin
    lengths = (3.0, 5.0, 7.0)
    g = distributed_fourier_grid(N, lengths)
    f, infinite, wide = ntuple(_ -> distributed_field(g), 3)
    fill!(parent(infinite), Inf)
    # The scale that keeps the largest value of rank 2 finite would remove the one of rank 1.
    RANK == 1 && (parent(wide)[1] = nextfloat(0.0))
    RANK == 2 && (parent(wide)[1] = floatmax() / 2)
    out, w = distributed_field(g), ntuple(_ -> distributed_field(g), 3)
    outputs = map(parent, (out, w...))
    foreach(rand!, outputs)
    before = map(copy, outputs)

    for operation in (
        x -> deriv!(out, x, g, 1),
        x -> gradient!(w, x, g),
        x -> divergence!(out, (f, f, x), g),
        x -> curl!(w, (f, x, f), g),
        x -> laplacian!(out, x, g),
        x -> project_divfree!((w[1], w[2], x), g),
        x -> exp_filter!(x, g),
        x -> dealias_two_thirds!(x, g),
        x -> staggered_shift!(out, x, g, (0, 1, 0)),
        x -> staggered_deriv!(out, x, g, 1, (0, 1, 0)),
    )
        @test_throws on_rank(1, "input values must be finite") operation(faulty(infinite, f))
    end
    single = distributed_field(distributed_fourier_grid(N, Float32.(lengths)))
    elsewhere = distributed_field(distributed_fourier_grid(N, lengths))
    borrowed = PencilArrays.PencilArray(PencilArrays.pencil(f), view(parent(f), :, :, :))
    # On a grid that gives each rank one line of cells, a field can use the wave numbers.
    thin = distributed_fourier_grid((4, 4, 1), (1.0, 1.0, 1.0); process_grid = (4, 1))
    line = distributed_field(thin)
    numbers = reshape(thin.kvec[1], size(parent(line)))
    shared = PencilArrays.PencilArray(PencilArrays.pencil(line), numbers)
    wave_numbers = copy(numbers)
    repeated, u = (w[1], w[1], w[2]), (f, f, f)
    for (message, operation) in (
        "axis must be an integer in 1:3" => () -> deriv!(out, f, g, faulty(4, 1)),
        "axis differs between MPI ranks" => () -> deriv!(out, f, g, faulty(2, 1)),
        "with element type Float64" => () -> deriv!(out, faulty(single, f), g, 1),
        "must use CPU Array storage" => () -> deriv!(out, faulty(borrowed, f), g, 1),
        "this grid's physical pencil" => () -> deriv!(out, faulty(elsewhere, f), g, 1),
        "alias private Fourier workspace" => () -> deriv!(faulty(g.staging, out), f, g, 1),
        "alias private Fourier workspace" => () -> deriv!(faulty(shared, line), line, thin, 1),
        "dynamic range is too wide" => () -> deriv!(out, wide, g, 1),
        "dynamic range is too wide" => () -> laplacian!(out, wide, g),
        "must be a three-tuple" => () -> gradient!(faulty(w[1:2], w), f, g),
        "gradient! output components" => () -> gradient!(faulty(repeated, w), f, g),
        "at least 3 vector components" => () -> divergence!(out, faulty(u[1:2], u), g),
        "alias each other" => () -> curl!(faulty(repeated, w), u, g),
        "alias input components" => () -> curl!(w, faulty((f, f, w[1]), u), g),
        "project_divfree! components" => () -> project_divfree!(faulty(repeated, w), g),
        "p must be ≥ 1" => () -> exp_filter!(out, g; p = faulty(0, 8)),
        "p must be an integer" => () -> exp_filter!(out, g; p = faulty(1.5, 8)),
        "p must not exceed" => () -> exp_filter!(out, g; p = faulty(big(2)^63, 8)),
        "α must be ≥ 0" => () -> exp_filter!(out, g; α = faulty(-1, 36)),
        "α must be a real number" => () -> exp_filter!(out, g; α = faulty(1im, 36)),
        "filter parameters differ" => () -> exp_filter!(out, g; α = faulty(35, 36)),
        "three integers in -1:1" => () -> staggered_shift!(out, f, g, faulty((0, 2, 0), (0, 1, 0))),
        "parameters differ" => () -> staggered_shift!(out, f, g, faulty((0, -1, 0), (0, 1, 0))),
        "axis must be an integer in 1:3" =>
            () -> staggered_deriv!(out, f, g, faulty(0, 1), (0, 1, 0)),
        "axis must be an integer in 1:3" =>
            () -> staggered_deriv!(out, f, g, faulty(4, 1), (0, 1, 0)),
    )
        @test_throws on_rank(1, message) operation()
    end
    another(fields) = faulty((fields[1], fields[2], elsewhere), fields)
    for operation in (
        () -> deriv!(faulty(elsewhere, out), f, g, 1),
        () -> gradient!(another(w), f, g),
        () -> gradient!(w, faulty(elsewhere, f), g),
        () -> divergence!(faulty(elsewhere, out), u, g),
        () -> divergence!(out, another(u), g),
        () -> curl!(another(w), u, g),
        () -> curl!(w, another(u), g),
        () -> laplacian!(faulty(elsewhere, out), f, g),
        () -> laplacian!(out, faulty(elsewhere, f), g),
        () -> project_divfree!(another(w), g),
        () -> exp_filter!(faulty(elsewhere, out), g),
        () -> dealias_two_thirds!(faulty(elsewhere, out), g),
        () -> staggered_shift!(faulty(elsewhere, out), f, g, (0, 1, 0)),
        () -> staggered_shift!(out, faulty(elsewhere, f), g, (0, 1, 0)),
    )
        @test_throws on_rank(1, "this grid's physical pencil") operation()
    end
    @test outputs == before && numbers == wave_numbers
end

@testset "Lengths without usable wave numbers are rejected" begin
    # The largest wave number is 3/4 of the largest number, so sums and squares overflow.
    short = distributed_fourier_grid(N, ntuple(_ -> 8pi / floatmax(), 3))
    f = distributed_field(short)
    u, w = ntuple(_ -> distributed_field(short), 3), ntuple(_ -> distributed_field(short), 3)
    check_inputs(
        "lengths must be a three-tuple of" => () -> distributed_fourier_grid(N, (1.0, 1.0f0, 1.0)),
        "lengths must be positive and finite" => () -> distributed_fourier_grid(N, (1.0, 0.0, 1.0)),
        "representable as Float64" => () -> distributed_fourier_grid(N, (1.0, 5e-324, 1.0)),
        "overflow" => () -> distributed_fourier_grid((2^62, 4, 4), (1.0, 1.0, 1.0)),
        "divergence spectral multiplier bound" => () -> divergence!(f, u, short),
        "curl spectral multiplier bound" => () -> curl!(w, u, short),
        "squared Laplacian wavenumbers" => () -> laplacian!(f, u[1], short),
    )
end
