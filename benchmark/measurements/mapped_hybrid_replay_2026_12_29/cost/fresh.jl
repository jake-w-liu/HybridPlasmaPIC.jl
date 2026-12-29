module FreshMapped
using HybridPlasmaPIC, Test, Serialization
const writer = Main.experiment == "primary"
const root = joinpath(Main.base, "fresh_mapped")
function sheared()
    mesh = PeriodicShearGrid(FourierGrid((7, 7, 7), (7.0, 7.0, 7.0)); amplitude = 0.25)
    p = ParticleSet{3,Float64}(343)
    load_sheared_uniform!(p, mesh; number_density = 1)
    p.v[1] .= sin.(0.03 .* eachindex(p.weight)) ./ 16
    init!(ShearedPeriodicHybridPIC(mesh, [p]; Te = 0.5))
end
function annular()
    mesh = ToroidalAnnulusGrid((3, 5, 3); R0 = 3.0, r_inner = 0.5, r_outer = 1.0)
    p = ParticleSet{3,Float64}(30)
    load_toroidal_annulus_cold!(p, mesh; number_density = 1)
    p.v[2] .= cos.(0.03 .* eachindex(p.weight)) ./ 32
    init!(ToroidalAnnulusHybridPIC(mesh, [p]; pe0 = 0.25))
end
function check(make)
    name = string(make)
    raw = joinpath(root, name)
    arc = raw * ".arc"
    next = raw * ".next"
    if writer
        mkpath(root)
        m = make()
        step!(m, m.owners, 1 / 4096)
        save_checkpoint(raw, m)
        archive_run(arc, m; rng_seed = 251)
        step!(m, m.owners, 1 / 8192)
        save_checkpoint(next, m)
    else
        mktempdir() do dir
            for (file, load!) in ((raw, load_checkpoint!), (arc, load_archive!))
                m = make()
                load!(m, file)
                tmp = joinpath(dir, "check")
                save_checkpoint(tmp, m)
                @test Main.identical(deserialize(raw), deserialize(tmp))
                step!(m, m.owners, 1 / 8192)
                save_checkpoint(tmp, m)
                @test Main.identical(deserialize(next), deserialize(tmp))
            end
        end
    end
    println(
        "fresh mapped schema ",
        deserialize(raw).schema,
        " ",
        name,
        " ",
        writer ? "wrote" : "reloaded and continued",
    )
end
@testset "Fresh mapped records" begin
    for f in (sheared, annular)
        @testset "$f" begin
            check(f)
        end
    end
end
end
