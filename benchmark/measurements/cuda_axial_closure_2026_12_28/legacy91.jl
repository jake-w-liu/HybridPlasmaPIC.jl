@testset "legacy axial CGL restore and resave" begin
    law = CGLElectrons{Float64}(0x1p60, 1.0)
    for shape in (CIC(), TSC()), k = 0:1
        st = build91(law, 4; shape, p = ions91(1))
        path = "legacy-$(nameof(typeof(shape)))-$k.chk"
        load_checkpoint!(st, path)
        saved = deserialize(path)
        @test saved.policy == 1
        current = snap91(st)
        @test isequal((; saved..., runtime = current.runtime), current)
        save_checkpoint("rewrite91.chk", st)
        @test isequal(deserialize("rewrite91.chk"), current)
        archive_run("rewrite91.arc", st; rng_seed = 0)
        reader = build91(law, 4; shape)
        load_archive!(reader, "rewrite91.arc")
        @test isequal(snap91(reader), current)
        step!(reader; dt = 1 / 256)
        @test snap91(reader).policy == 2
        @test !iszero(snap91(reader).fields.E[1][1])
        save_checkpoint("upgrade91.chk", reader)
        load_checkpoint!(st, "upgrade91.chk")
        @test isequal(snap91(reader), snap91(st))
    end
end
@testset "RK4 minimum clock previous count" begin
    for nb in (1, 2, 3, 7, 2^23 - 1, typemax(Int)), k in (1, 2, 3, 5, 100, 1000)
        h = (6floatmin(Float64)) * nb
        while h / nb / 6 < floatmin(Float64)
            h = nextfloat(h)
        end
        while prevfloat(h) / nb / 6 >= floatmin(Float64)
            h = prevfloat(h)
        end
        @test K91._ch_fixed_step(h, nb) == (h, nb)
        @test_throws ArgumentError K91._ch_fixed_step(prevfloat(h), nb)
        t = 0.0
        for _ = 1:k
            t += h
        end
        @test K91._ch_rk4_opening(t, k + 1, nb)
        @test !K91._ch_rk4_opening(prevfloat(t), k + 1, nb)
    end
end
flush(stdout)
include("extreme91.jl")
