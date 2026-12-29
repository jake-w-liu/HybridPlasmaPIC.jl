@testset "Local optical inventory cost" begin
    # The single device holds the complete sorted table for this microbenchmark.
    # Measure just the status boundary and optical replay. No communicator.
    for capacity in (257, 65537, 1048576)
        cfg = (; capacity, seed = 0x19778824557724ef)
        ctrl = (; rank = 0, size = 1, status = dev(zeros(Int64, 3)), stream = CUDA.stream())
        stock = K._dcp_photo_stock(ctrl, cfg)
        st = (; ctrl..., configuration = (photoionization = cfg,), photo_stock = stock)
        fields = K._ces_fields(4096)
        foreach(a -> fill!(a, 0.0), K._ces_arrays(fields))
        old() = K._ch_launch!(st, "slab fields", K._ch_vector_values!, 4096, K._ces_arrays(fields))
        live() = K._dcp_photo_native_stock(st, fields)
        @test old() === nothing
        @test live() === nothing
        b = CUDA.@allocated live()
        @test iszero(b)
        times = map(1:23) do i
            if isodd(i)
                a = @timed old()
                c = @timed live()
            else
                c = @timed live()
                a = @timed old()
            end
            (a.time, c.time, a.bytes, c.bytes)
        end
        median(k) = sort(map(x -> x[k], times))[12]
        println((;
            capacity,
            baseline = median(1),
            guarded = median(2),
            oldhost = median(3),
            newhost = median(4),
            gpu = b,
        ))
        flush(stdout)
    end
end
