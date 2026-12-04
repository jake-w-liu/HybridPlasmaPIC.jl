# Float-edge regressions for the particle boundaries and the cell_index ↔
# deposition convention: the half-open [lo,hi) contract at the periodic seam,
# non-finite rejection at the absorbing boundary, and cell/deposit agreement
# for positions on or just outside the box edges.

using HybridPlasmaPIC, Test

@testset "boundary float edges" begin
    @testset "apply_periodic! keeps the seam inside [lo,hi)" begin
        # mod(-1e-20, 1.0) rounds to exactly 1.0: the wrap must fold hi back to lo.
        ps = ParticleSet{1,Float64}(2)
        ps.x[1] .= [-1e-20, 0.5]
        apply_periodic!(ps, (0.0,), (1.0,))
        @test ps.x[1] == [0.0, 0.5]
        # Nonzero lo: l + mod(x−l, L) can round up to hi even when mod < L.
        ps = ParticleSet{1,Float64}(1)
        ps.x[1][1] = prevfloat(1.0)
        apply_periodic!(ps, (1.0,), (1.1,))
        @test ps.x[1][1] == 1.0
    end

    @testset "apply_absorbing! rejects non-finite positions" begin
        # Non-finite values on the first or a later axis are not silently removed.
        for (D, bad) in ((1, Inf), (2, NaN))
            ps = ParticleSet{D,Float64}(2)
            foreach(x -> fill!(x, 0.5), ps.x)
            ps.x[D][1] = bad
            lo, hi = ntuple(_ -> 0.0, D), ntuple(_ -> 1.0, D)
            @test_throws ArgumentError apply_absorbing!(ps, lo, hi)
            @test nparticles(ps) == 2
        end
        # Finite out-of-box particles, including x == hi, are the sanctioned loss.
        ps = ParticleSet{1,Float64}(3)
        ps.x[1] .= [-0.1, 0.5, 1.0]
        @test apply_absorbing!(ps, (0.0,), (1.0,)) == 2
        @test ps.x[1] == [0.5]
    end

    @testset "cell_index matches the deposition cell at the box edges" begin
        n = 16
        g = FourierGrid((n,), (1.0,))
        function deposit(x)
            ps = ParticleSet{1,Float64}(1)
            ps.x[1][1] = x
            ps.weight[1] = 1.0
            ρ = zeros(n)
            deposit_scalar!(ρ, ps, ps.weight, g, CIC())
            return cell_index(ps, g)[1], ρ
        end
        # An integral stencil coordinate puts the full CIC weight on the base
        # node, so argmax(ρ) is the deposit's home cell. x == L is the image of
        # 0, -1e-20 wraps to node 1 and an out-of-box -0.25 folds to 0.75.
        for (x, expected) in ((0.0, 1), (0.5, 9), (1.0, 1), (-1e-20, 1), (-0.25, 13))
            ci, ρ = deposit(x)
            @test ci == argmax(ρ) == expected
        end
        # prevfloat(L) lies in the last cell; its stencil spans nodes 16 and 1.
        ci, ρ = deposit(prevfloat(1.0))
        @test ci == 16
        @test ρ[16] + ρ[1] ≈ 1.0
        @test all(iszero, ρ[2:15])
    end

    @testset "sort/histogram smoke across the wrapped seam" begin
        g = FourierGrid((16,), (1.0,))
        ps = ParticleSet{1,Float64}(3)
        ps.x[1] .= [-1e-20, 0.97, 0.5]
        ps.id .= UInt64[1, 2, 3]
        apply_periodic!(ps, (0.0,), (1.0,))
        ppc = particles_per_cell(ps, g)
        @test sum(ppc) == 3 && ppc[1] == ppc[16] == ppc[9] == 1
        sort_particles!(ps, g)
        @test issorted(cell_index(ps, g))
        @test sort(ps.id) == UInt64[1, 2, 3]
    end
end
