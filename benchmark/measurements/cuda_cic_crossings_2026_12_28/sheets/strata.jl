include("sheet.jl")
function probestrata(D, P, T)
    offsets = [ntuple(d -> (mod(s * (2 * d - 1), P) + 0.5) / P, D) for s = 0:P-1]
    path = joinpath(
        dirname(dirname(@__DIR__)),
        "cuda_cartesian_electrostatic_2026_12_27",
        "cewave2.txt",
    )
    text = only(filter(startswith("(D = $D, T = $T, P = $P,"), readlines(path)))
    mesh = only(match(r", mesh = \[([^\]]+)\]", text).captures)
    x, v = map(s -> parse.(Float64, split(s)), split(mesh, ";"))
    Ms = (8, 16, 32, 64, 128, 256)
    errors = map(Ms) do m
        ref = continuum(sheet(D, :classical, m, offsets))
        z = particles(D, :classical, m, :CIC, offsets; T)
        err(z, ref)[1:2]
    end
    p = order.(errors[1:end-1], errors[2:end])
    delta = maximum(max(abs(errors[i][1] - x[i]), abs(errors[i][2] - v[i])) for i = 1:3)
    println((; D, P, T, delta, p, errors))
    @test delta < (T === Float64 ? 1e-9 : 6e-5)
    @test all(within, p[1:2])
end
@testset "CIC quiet loading compared with archive" begin
    for D = 1:3, P in (8, 32), T in (Float64, Float32)
        probestrata(D, P, T)
    end
    println((; maxrss = Int(Sys.maxrss())))
end
