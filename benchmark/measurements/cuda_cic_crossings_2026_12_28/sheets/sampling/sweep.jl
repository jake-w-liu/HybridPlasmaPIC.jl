include("line.jl")
module Control
include("../sheet.jl")
end
function sweep(p, P)
    previous = nothing
    for m in MESH
        z = line(m, P, p)
        if m in (8, 256)
            ref = Control.particles(1, :classical, m, SHAPES[p], Tuple((0.5:P) ./ P))
            I = vec(permutedims(reshape(1:P*m, P, m)))
            @test maximum(abs, z.x[I] - vec(ref.x)) / A < 1e-11
            @test maximum(abs, z.v[I] - ref.v[1, :]) / A < 1e-11
        end
        if previous !== nothing
            order = orders(previous, z.err)
            println((; shape = SHAPES[p], P, m, z.err, order, within = pass(order)))
        end
        previous = z.err
    end
    flush(stdout)
end
@testset "Independent line and plane comparison" begin
    for p = 1:3, P in LOADING[p]
        sweep(p, P)
    end
end
