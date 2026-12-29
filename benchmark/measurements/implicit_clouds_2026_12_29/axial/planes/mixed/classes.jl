using HybridPlasmaPIC, Test
function classify(n::NTuple{D,Int}) where {D}
    m = prod(n)
    cells = CartesianIndices(n)
    z = zeros(3 + 6m)
    z[1:3] .= 1:3
    for combination in CartesianIndices(ntuple(_ -> D + 1, 6))
        gradient = true
        common = 0
        for c = 1:6
            d = combination[c] - 1
            active = d != 0 && n[d] > 1
            if active
                gradient &= mod1(c, 3) == d
                common = common == 0 ? d : common == d ? d : -1
            end
            for (i, I) in enumerate(cells)
                z[3+(c-1)*m+i] = active && I[d] == n[d] ? 1.0 + c : -1.0
            end
        end
        @test HybridPlasmaPIC._implicit_em_vacuum_axes(z, n) == (gradient, common)
    end
    for a = 1:D, b = 1:D
        (a == b || n[a] == 1 || n[b] == 1) && continue
        for c = 1:6
            fill!(z, 0)
            for (i, I) in enumerate(cells)
                z[3+(c-1)*m+i] = I[a] == n[a] && I[b] == n[b]
            end
            @test HybridPlasmaPIC._implicit_em_vacuum_axes(z, n) == (false, -1)
        end
    end
end
@testset "Constant, axial, transverse and corner supports" begin
    for n in ((3, 3), (1, 3, 5), (3, 5, 3), (1, 1, 3), (5, 1, 1))
        classify(n)
    end
end
