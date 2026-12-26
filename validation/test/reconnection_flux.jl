module ReconnectionFluxTests
using FFTW, HybridPlasmaPIC, Test
include(joinpath(@__DIR__, "..", "32_magnetic_reconnection", "run.jl"))

function _sample_allocations(mesh, bx, by, ez)
    _flux_points(mesh, bx, by, ez)
    return @allocated _flux_points(mesh, bx, by, ez)
end

@testset "Reconnection needs a finite growth history of the full duration" begin
    run = (; m1_0 = 0.5, m1_max = 2.0, growth = 4.0, nsamples = 10)
    @test _flux_growth_check("sheet", run, 10)[5] == 0
    @test _flux_growth_check("sheet", run, 11)[5] > 0
    bad = (; run..., growth = Inf)
    @test !isfinite(_flux_growth_check("sheet", bad, 10)[5])
end

@testset "The heat sees Nyquist and interpolation keeps positive odd-grid modes" begin
    mesh = _FluxMesh((8, 12), (2pi, 2pi))
    # A y derivative can create current on the x Nyquist plane, and conversely.
    x = [(-1.0)^i * sinpi(j / 6) for i = 0:7, j = 0:11]
    y = [cospi(i / 4) * (-1.0)^j for i = 0:7, j = 0:11]
    @test mesh.kx[5] == 0 && mesh.ky[7] == 0
    @test _flux_laplacian(mesh, x) ≈ -(4^2 + 1) * x
    @test _flux_laplacian(mesh, y) ≈ -(6^2 + 1) * y
    wave(n, m) = [sinpi(6i / n + 8j / m) for i = 0:(n-1), j = 0:(m-1)]
    @test _flux_refine(fft(wave(7, 9))) ≈ wave(7 * _FLUX_REFINEMENT, 9 * _FLUX_REFINEMENT)
    odd = _FluxMesh((7, 9), (2pi, 2pi))
    @test _flux_refine!(odd.work, fft(wave(7, 9))) ≈
          wave(7 * _FLUX_REFINEMENT, 9 * _FLUX_REFINEMENT)
end

@testset "Flux, current and field at the X and O points" begin
    # A = sin(q(y - s)) (δ cos(k(x - r)) - 1) has its valley at y = s + Ly/4, the X point at x = r
    # and the O point half a wave away. Every field is an eigenfunction, so the differences follow.
    n, (Lx, Ly), δ = (16, 32), (4.0, 7.0), 0.3
    k, q, r, s = 2pi / Lx, 2pi / Ly, 0.37, 0.13
    grid(f) = [f((i - 1) * Lx / n[1], (j - 1) * Ly / n[2]) for i = 1:n[1], j = 1:n[2]]
    Bx = grid((x, y) -> q * cos(q * (y - s)) * (δ * cos(k * (x - r)) - 1))
    By = grid((x, y) -> k * δ * sin(q * (y - s)) * sin(k * (x - r)))
    A = grid((x, y) -> sin(q * (y - s)) * (δ * cos(k * (x - r)) - 1))
    mesh = _FluxMesh(n, (Lx, Ly))
    wave = grid((x, y) -> cos(k * x) * sin(2q * y))
    @test _flux_laplacian(mesh, wave) ≈ -(k^2 + 4q^2) * wave
    points = _flux_points(mesh, Bx, By, 3A)
    @test points.flux ≈ 2δ rtol = 1e-4
    # The current is -∇²A. Slopes over one fine cell leave errors below 0.3 percent.
    @test points.current ≈ 2δ * (k^2 + q^2) rtol = 3e-3
    @test points.electric ≈ 6δ rtol = 3e-3
    @test points.laplacian ≈ -6δ * (k^2 + q^2) rtol = 3e-3
    @test points.j_laplacian ≈ -2δ * (k^2 + q^2)^2 rtol = 3e-3
end

@testset "Fourier buffers are private to one history and samples are detached" begin
    n, lengths = (8, 12), (3.0, 5.0)
    mesh, other = _FluxMesh(n, lengths), _FluxMesh(n, lengths)
    bx = [sinpi(j / 6) + cospi(i / 4) for i = 0:7, j = 0:11]
    by = [sinpi(i / 4) * sinpi(j / 6) for i = 0:7, j = 0:11]
    ez = [cospi(i / 4) * sinpi(j / 6) for i = 0:7, j = 0:11]
    saved = map(copy, (bx, by, ez))
    first_sample = _flux_points(mesh, bx, by, ez)
    @test isbits(first_sample)
    @test _sample_allocations(mesh, bx, by, ez) == 0
    @test !Base.mightalias(mesh.work.fine, other.work.fine)
    # Unused padding must be cleared before each interpolation. Heat and
    # field diagnostics reuse the same coarse Fourier buffers.
    fill!(mesh.work.fine, complex(NaN, NaN))
    @test _flux_points(mesh, by, ez, bx) == _flux_points(other, by, ez, bx)
    lap = _flux_laplacian(mesh, ez)
    @test_throws DimensionMismatch _flux_points(mesh, by, zeros(reverse(n)), bx)
    @test_throws DimensionMismatch _flux_laplacian(mesh, zeros(7, 12))
    @test _flux_points(mesh, bx, by, ez) == first_sample
    @test first_sample == _flux_points(other, bx, by, ez)
    @test lap == _flux_laplacian(other, ez)
    @test (bx, by, ez) == saved
end

@testset "The law and the laws that miss a term" begin
    row(flux, electric_part, terms...) = (; flux, electric_part, NamedTuple{_FLUX_TERMS}(terms)...)
    # The change is -3 at last, and the terms add up to -2.75.
    start = row(1.0, 0.0, 0.0, 0.0, 0.0)
    errors = _flux_errors([start, row(-2.0, -3.0, -4.0, 0.5, 0.75)])
    @test errors.law == 0.25
    @test errors.without == (; resistive = 4.25, hyperresistive = 0.25, inertial = 0.5)
    # An erroneous E integral can leave the combined law exact.
    cancelled = _flux_errors([start, row(-2.0, 3.0, -4.0, 0.25, 0.75)])
    @test cancelled.law == 0
    @test cancelled.ohm == cancelled.faraday == 6
end

@testset "Compare flux increments on the common time grid" begin
    coarse = [(; time = t, flux = t + 1) for t = 0:2]
    fine = [(; time = t, flux = t - 4) for t = 0:0.5:2]
    @test _flux_change_difference(fine, coarse) == 0
    fine[2] = (; time = 0.5, flux = -2.5)
    @test _flux_change_difference(fine, coarse) == 0
    @test _flux_change_difference(fine, [(; time = t, flux = t) for t = 0:0.5:2]) == 1
    @test_throws ErrorException _flux_change_difference(fine[1:end-1], coarse)
    @test_throws ErrorException _flux_change_difference(fine, reverse(coarse))
end

@testset "Coupled force-free decay has three independently predicted rates" begin
    mktempdir() do dir
        rows = _force_free_rows(dir, "sheet")
        @test length(rows) == 3 * 2 * 4
        @test all(row -> isfinite(row[5]) && row[5] <= row[6], rows)
        for (name, rate) in (("resistive", 0.5), ("hyperresistive", 0.25), ("inertial", 0.375))
            lines = readlines(joinpath(dir, "sheet_force_free_$(name)_64.csv"))
            # The CSV header precedes the initial state and all 64 updates.
            @test first(split(first(lines), ',')) == "time"
            times = [parse(Float64, first(split(line, ','))) for line in lines[2:end]]
            @test times == (0:64) ./ 64
            closing = parse.(Float64, split(last(lines), ','))
            @test closing[2] ≈ 0.5 * exp(-rate) atol = 1e-8
            @test closing[4] ≈ rate * 0.5 * exp(-rate) atol = 1e-8
            @test closing[8] == 1 - 1 / 128
        end
    end
end

@testset "A few steps of a resistive sheet" begin
    p = merge(
        first(_flux_profiles()),
        (;
            cells = (16, 32),
            particles_per_cell = 16,
            eta = 0.05,
            eta_h = 1e-4,
            duration = 0.1,
            dt = 0.05,
        ),
    )
    history = _flux_history(p)
    opening = first(history.rows)
    # The seed 0.1 cos(kx) sech² puts twice its height between the points. The coarse cells
    # resolve the sheet to a few percent.
    @test opening.flux ≈ 0.2 rtol = 0.05
    @test [row.time for row in history.rows] ≈ [0.0, 0.05, 0.1]
    @test last(history.rows).inertial == 0
    currents = [row.current for row in history.rows]
    @test last(history.rows).resistive ≈ -0.05^2 * (currents[1] / 2 + currents[2] + currents[3] / 2)
    bends = [row.j_laplacian for row in history.rows]
    @test last(history.rows).hyperresistive ≈ 5e-6 * (bends[1] / 2 + bends[2] + bends[3] / 2)
    @test last(history.rows).ohmic > 0
    @test last(history.rows).power_ratio != 1
    totals = _flux_totals(p, history)
    @test isfinite(totals.ohm_error) && isfinite(totals.faraday_error)
    history.rows[end] = (; last(history.rows)..., power_ratio = NaN)
    @test_throws ErrorException _flux_totals(p, history)
end
end # module
