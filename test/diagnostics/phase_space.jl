# Weighted histograms of the particle velocities and positions.
using HybridPlasmaPIC, Test, Main.TestSupport

# Positions along the second axis and velocities along the third.
function ions(x, v, weight)
    ps = ParticleSet{2,float(eltype(v))}(length(x))
    foreach(a -> fill!(a, 0), ps.x)
    ps.x[2] .= x
    ps.v[3] .= v
    ps.weight .= weight
    return ps
end
sample() = ions(0:5, [-0.5, 0, 0.25, 0.5, 1, 1.5], [1, 2, 4, 8, 16, 32])

@testset "A velocity histogram sums the weights in each bin" begin
    # The upper edge belongs to the last bin, and other velocities do not count.
    bounds = (; vmin = 0, vmax = 1)
    @test velocity_histogram(sample(), 3; nbins = 2, bounds...) == ([0.25, 0.75], [6, 24])
    # Without bounds the bins cover all velocities.
    @test velocity_histogram(sample(), 3; nbins = 2) == ([0, 1], [7, 56])
    @test sum(last(velocity_histogram(sample(), 3))) == 63
    @test length(first(velocity_histogram(sample(), 3))) == 64
    # A single velocity gets bins of total width one.
    centers = [3.125, 3.375, 3.625, 3.875]
    @test velocity_histogram(ions(0, 3, [2]), 3; nbins = 4) == (centers, [2, 0, 0, 0])
    # Adding one to these numbers does not change them.
    for large in (3.0f7, 2.0^60)
        @test last(velocity_histogram(ions(0, large, [2]), 3; nbins = 4)) == [2, 0, 0, 0]
    end
    empty = ions(Float64[], Float64[], Float64[])
    @test velocity_histogram(empty, 1; nbins = 2, bounds...) == ([0.25, 0.75], [0, 0])
end

@testset "A phase-space histogram sums the weights in each cell" begin
    bounds = (; xmin = 0, xmax = 4, vmin = 0, vmax = 1)
    cells = phase_space_histogram(sample(), 2, 3; nx = 2, nv = 2, bounds...)
    @test cells == ([1, 3], [0.25, 0.75], [2 0; 4 24])
    cells = phase_space_histogram(sample(), 2, 3; nx = 5, nv = 2)
    @test cells == (0.5:4.5, [0, 1], [1 0; 2 0; 4 0; 0 8; 0 48])
    @test size(last(phase_space_histogram(sample(), 2, 3))) == (64, 64)
    cells = phase_space_histogram(ions([7], [3], [2]), 2, 3; nx = 2, nv = 1)
    @test cells == ([7.25, 7.75], [3.5], reshape([2, 0], 2, 1))
    for large in (3.0f7, 2.0^60)
        cells = phase_space_histogram(ions(large, large, [2]), 2, 3; nx = 2, nv = 2)
        @test last(cells) == [2 0; 0 0]
    end
    empty = ions(Float64[], Float64[], Float64[])
    @test iszero(last(phase_space_histogram(empty, 1, 1; bounds...)))
end

@testset "Invalid histograms are rejected" begin
    velocities(ps = sample(), comp = 3; options...) = velocity_histogram(ps, comp; options...)
    phases(ps = sample(), sdim = 2, vcomp = 3; options...) =
        phase_space_histogram(ps, sdim, vcomp; options...)
    empty = ions(Float64[], Float64[], Float64[])
    wrong_x, wrong_v, wrong_w = ions([NaN], [0], [1]), ions([0], [NaN], [1]), ions([0], [0], [NaN])
    unit = (; vmin = 0, vmax = 1)
    check_inputs(
        "nbins must be positive" => () -> velocities(; nbins = 0),
        "velocity component must be in 1:3, got 0" => () -> velocities(sample(), 0),
        "velocity component must be in 1:3, got 4" => () -> velocities(sample(), 4),
        "bounds must be provided" => () -> velocities(empty; vmin = 0),
        "bounds must be provided" => () -> velocities(empty; vmax = 0),
        "velocity lower bound must be finite" => () -> velocities(; vmin = NaN),
        "velocity upper bound must be finite" => () -> velocities(; vmax = Inf),
        "velocity[1] must be finite" => () -> velocities(wrong_v; unit...),
        "weight[1] must be finite" => () -> velocities(wrong_w),
        "nx must be positive" => () -> phases(; nx = 0),
        "nv must be positive" => () -> phases(; nv = 0),
        "spatial dimension must be in 1:2, got 0" => () -> phases(sample(), 0),
        "spatial dimension must be in 1:2, got 3" => () -> phases(sample(), 3),
        "velocity component must be in 1:3, got 4" => () -> phases(sample(), 2, 4),
        "bounds must be provided" => () -> phases(empty; unit...),
        "position lower bound must be finite" => () -> phases(; xmin = -Inf),
        "position upper bound must be finite" => () -> phases(; xmax = Inf),
        "velocity lower bound must be finite" => () -> phases(; vmin = -Inf),
        "velocity upper bound must be finite" => () -> phases(; vmax = Inf),
        "position[1] must be finite" => () -> phases(wrong_x; xmin = 0, xmax = 1),
        "velocity[1] must be finite" => () -> phases(wrong_v; unit...),
        "weight[1] must be finite" => () -> phases(wrong_w),
    )
end
