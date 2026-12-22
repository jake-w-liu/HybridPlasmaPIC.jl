# Temporary: the random tests of the electromagnetic models with other seeds.
using Test
for shift = 1000:1000:12000, name in ("full_pic", "empic", "empic_species", "empic_restart")
    path, label = joinpath(@__DIR__, name * ".jl"), Symbol(name, "_", shift)
    text = replace(read(path, String), "Xoshiro(" => "Xoshiro($shift + ")
    sandbox = @eval(Main, module $label end)
    @testset "$name with the seeds plus $shift" begin
        Base.include_string(sandbox, text, path)
    end
end
