function serial174(D, T, isphoto, c; legacy = false)
    a = 1 << 54
    r = legacy ? 1 // 1 : (a - 1) // (a + 1)
    b = (frequency = (r, 2 // 3), temperature = r, seed = 53)
    p = (;
        rate = r,
        capacity = 3,
        weight = 1 // 16,
        velocity = (1 // 8, -1 // 4, 5 // 16),
        seed = 116,
        tag = 0xff,
    )
    f = (;
        hazard = r,
        capacity = 7,
        weight = 1 // 16,
        photon_energy = 1,
        binding_energy = (a - 1) // (a + 1),
        seed = 5,
        tag = 0x02,
    )
    kw = isphoto ? (; photoionization = f) : (; pair_supply = p)
    return make174(
        D,
        T;
        counts = c,
        shape = CIC(),
        dt = 1,
        velocity_bath = b,
        source_order = :bath_then_birth,
        kw...,
    )
end
function save174()
    dir = joinpath(root174, "handover")
    mkpath(dir)
    for D = 1:3, T in (Float32, Float64), isphoto in (false, true)
        tag = joinpath(dir, "$D-$T-$isphoto")
        src = serial174(D, T, isphoto, (1, 3))
        first = snap174(step!(src))
        @test first.step == 1
        @test isphoto ? first.photo_source.phase.born > 0 : first.pair_source.born == 0
        save_checkpoint(tag * ".raw", src)
        archive_run(tag * ".arc", src; rng_seed = 153)
        @test HP.load_run(tag * ".arc").meta.backend == "CUDA"
        @test isequal(first, HP.load_run(tag * ".arc").state)
        @test isequal(first, deserialize(tag * ".raw"))
        following = [snap174(step!(src)) for _ = 1:2]
        serialize(tag * ".next", following)
    end
end
function expected174(s, writer)
    writer === nothing && return s
    @test s.runtime.cuda == s.runtime.cufft == writer
    reader = string(Base.pkgversion(CUDA))
    @test reader != writer
    runtime = (; s.runtime..., cuda = reader, cufft = reader)
    return (; s..., runtime)
end
function reload174(writer = nothing)
    dir = joinpath(root174, "handover")
    for D = 1:3, T in (Float32, Float64), isphoto in (false, true)
        tag = joinpath(dir, "$D-$T-$isphoto")
        prev = deserialize(tag * ".raw")
        next = deserialize(tag * ".next")
        dst = serial174(D, T, isphoto, (0, 0))
        incompatible = serial174(D, T, isphoto, (0, 0); legacy = true)
        backup = snap174(incompatible)
        for (reader, file) in ((load_checkpoint!, tag * ".raw"), (load_archive!, tag * ".arc"))
            @test_throws ArgumentError reader(incompatible, file)
            @test isequal(backup, snap174(incompatible))
            @test reader(dst, file) === dst
            @test isequal(expected174(prev, writer), snap174(dst))
            for expected in next
                @test isequal(expected174(expected, writer), snap174(step!(dst)))
            end
        end
    end
end
