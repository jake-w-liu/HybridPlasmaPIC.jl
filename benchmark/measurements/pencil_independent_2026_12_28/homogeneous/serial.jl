include("base.jl")
include("dense.jl")
@testset "exact homogeneous Vlasov-Maxwell reduction serial" begin
    dense_case(:spectral, (3, 5, 3), (1, 1))
    dense_case(:spectral, (3, 5, 3), (1, 1); scale = 1 // 64)
    dense_case(:spectral, (7,), (1, 1); T = Float32, scale = 1 // 64)
    dense_case(:yee, (5, 3), (2, 4); scale = 1 // 64)
    dense_case(:spectral, (7,), (1, 1); T = Float32)
    dense_case(:yee, (5,), (2, 4))
    dense_case(:yee, (5, 3), (2, 1); howmany = 2)
    dense_case(:yee, (2, 2, 2), (1, 1); howmany = 2)
end
