# Temporary: the random tests of the electromagnetic models with other seeds.
using Test
for shift = 500:1000:39500, name in ("full_pic", "empic", "empic_species", "empic_restart")
    name == "full_pic" || shift < 20000 || continue
    path, label = joinpath(@__DIR__, name * ".jl"), Symbol(name, "_", shift)
    text = replace(read(path, String), "Xoshiro(" => "Xoshiro($shift + ")
    sandbox = @eval(Main, module $label end)
    @testset "$name with the seeds plus $shift" begin
        Base.include_string(sandbox, text, path)
    end
end
