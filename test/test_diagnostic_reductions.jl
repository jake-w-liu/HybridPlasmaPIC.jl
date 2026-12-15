using HybridPlasmaPIC, Test

function _weighted_particles(weights, vx, vy, vz)
    ps = ParticleSet{1,Float64}(length(weights))
    ps.weight .= weights
    ps.v[1] .= vx
    ps.v[2] .= vy
    ps.v[3] .= vz
    return ps
end

@testset "diagnostic scalar and array reductions" begin
    @test sum_diagnostics([1, 2, 3]) == 6
    @test min_diagnostics([3.0, -2.0, 5.0]) == -2.0
    @test max_diagnostics([3.0, -2.0, 5.0]) == 5.0

    arrays = [[1.0, 2.0, 3.0], [0.5, -1.0, 4.0], [2.0, 3.0, -2.0]]
    @test sum_diagnostics(arrays) == [3.5, 4.0, 5.0]
    @test min_diagnostics(arrays) == [0.5, -1.0, -2.0]
    @test max_diagnostics(arrays) == [2.0, 3.0, 4.0]

    flags = BitVector([true, false])
    @test sum_diagnostics([true]) === 1
    @test sum_diagnostics([flags, trues(2)]) == [2, 1]
    @test eltype(sum_diagnostics([falses(0)])) === Int
    @test flags == [true, false]

    @test_throws ArgumentError sum_diagnostics(Any[])
    @test_throws ArgumentError reduce_diagnostics([1, 2]; op = :mean)
    @test_throws DimensionMismatch sum_diagnostics([[1.0, 2.0], [1.0 2.0]])
    @test_throws ArgumentError sum_diagnostics(Any[1.0, "bad"])
end

@testset "nested diagnostic reductions preserve structure" begin
    locals = [
        (
            energy = (kinetic = 1.0, magnetic = 2.0, total = 3.0),
            momentum = (1.0, 2.0, 3.0),
            hist = [1, 0, 2],
        ),
        (
            energy = (kinetic = 4.0, magnetic = 5.0, total = 9.0),
            momentum = (-1.0, 1.0, 0.0),
            hist = [0, 3, 4],
        ),
        (
            energy = (kinetic = 2.5, magnetic = 1.5, total = 4.0),
            momentum = (0.5, -3.0, 1.0),
            hist = [2, 2, 0],
        ),
    ]

    reduced = sum_diagnostics(locals)
    @test keys(reduced) == (:energy, :momentum, :hist)
    @test reduced.energy == (kinetic = 7.5, magnetic = 8.5, total = 16.0)
    @test reduced.momentum == (0.5, 0.0, 4.0)
    @test reduced.hist == [3, 5, 6]

    @test_throws ArgumentError sum_diagnostics([
        (energy = 1.0, momentum = 2.0),
        (energy = 3.0, current = 4.0),
    ])
    @test_throws ArgumentError sum_diagnostics([(1.0, 2.0), (3.0,)])
end

@testset "split particle diagnostics reduce to serial values" begin
    weights = [1.0, 0.5, 2.0, 1.5, 0.25]
    vx = [1.0, -2.0, 0.5, 3.0, -4.0]
    vy = [0.0, 1.0, -1.5, 2.5, 3.0]
    vz = [2.0, 0.0, -1.0, 1.0, -0.5]

    serial = _weighted_particles(weights, vx, vy, vz)
    parts = [_weighted_particles(weights[r], vx[r], vy[r], vz[r]) for r in (1:2, 3:4, 5:5)]
    locals = [(number = sum(p.weight), momentum = total_momentum(p)) for p in parts]
    reduced = sum_diagnostics(locals)
    @test reduced.number ≈ sum(serial.weight)
    for c = 1:3
        @test reduced.momentum[c] ≈ total_momentum(serial)[c]
    end
end
