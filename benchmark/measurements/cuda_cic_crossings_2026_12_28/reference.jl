include("planes.jl")
@testset "Unwrapped diagonal planes" begin
    for D = 1:3
        previous = nothing
        for m in (8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
            r = crossing(D, m)
            if m <= 64
                z = plane_solution(D, m, CIC())
                @test maximum(abs, r.x .- z.x) < 1e-13
                @test maximum(abs, r.v .- z.v) < 1e-13
                @test iszero(r.shifts)
            else
                @test r.extent > 0.5 && r.shifts > 0
            end
            p =
                previous === nothing ? nothing :
                log2.((previous.mesh_x / r.mesh_x, previous.mesh_v / r.mesh_v))
            println((; D, m, r.shifts, r.extent, r.position, r.velocity, r.mesh_x, r.mesh_v, p))
            previous = r
        end
    end
end
