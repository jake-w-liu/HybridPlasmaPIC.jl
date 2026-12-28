include("angle_setup.jl")
@testset "Fresh-process continuation with changed populations" for (T, cross) in (
    (Float64, true),
    (Float32, false),
)
    raw, arc, now, after = paths(T, cross)
    for (load, file) in ((load_checkpoint!, raw), (load_archive!, arc))
        reader = load(model(T, cross; n = 0), file)
        @test isequal(snap(reader), deserialize(now))
        @test isequal(snap(step!(reader; dt = 0)), deserialize(now))
        @test isequal(snap(step!(reader)), deserialize(after))
    end
end
