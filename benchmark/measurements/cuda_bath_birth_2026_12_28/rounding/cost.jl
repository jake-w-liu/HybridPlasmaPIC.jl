function buffers174(st)
    ptrs = UInt[]
    for (r, w) in zip(st.species, st.motion)
        extra = w.offsets === nothing ? () : (w.offsets.accepted..., w.offsets.proposed...)
        for a in (
            r.x...,
            r.v...,
            r.weight,
            r.id,
            r.tag,
            w.x...,
            w.v...,
            w.bath.before...,
            w.bath.spare...,
            w.bath.transfer,
            extra...,
        )
            isempty(a) || push!(ptrs, UInt(pointer(a)))
        end
    end
    for f in (st.fields, st.candidate), a in (f.rho, f.E...)
        push!(ptrs, UInt(pointer(a)))
    end
    sort!(ptrs)
end
function resources174(T, N)
    println("resource ", T, " ", N)
    flush(stdout)
    law = (;
        rate = N * 8,
        capacity = N,
        weight = 1 // 65536,
        velocity = (0.125, 0.25, -0.5),
        seed = 33,
    )
    bath = (; frequency = (0.25, 0.5), temperature = 1 // 32, seed = 812)
    st = make174(2, T; pair_supply = law, velocity_bath = bath, source_order = :bath_then_birth)
    caller = CUDA.stream()
    prior = CUDA.context()
    step!(st)
    @test st.pair_supply.born == N && st.pair_supply.last_born == N && st.bath.total_work == 0
    ptrs = buffers174(st)
    @test allunique(ptrs)
    @test length(ptrs) == (T === Float32 ? 56 : 48)
    for _ = 1:4
        step!(st)
        @test buffers174(st) == ptrs
    end
    GC.gc(true)
    CUDA.synchronize()
    base = CUDA.used_memory()
    before = st.step
    gbytes = CUDA.@allocated for _ = 1:12
        step!(st)
    end
    t = @timed for _ = 1:12
        step!(st)
    end
    GC.gc(true)
    CUDA.synchronize()
    consumed = CUDA.used_memory()
    @test st.step == before + 24 && st.pair_supply.born == N && st.pair_supply.last_born == 0
    @test buffers174(st) == ptrs
    @test CUDA.stream() === caller && CUDA.context() == prior
    @test gbytes == 0
    @test base == consumed
    println(
        "resources ",
        (;
            T,
            N,
            pointers = length(ptrs),
            base,
            consumed,
            gbytes,
            hostper = t.bytes / 12,
            msper = t.time * 1e3 / 12,
            RSS = Sys.maxrss(),
        ),
    )
    flush(stdout)
end
@testset "A174 resident buffer ownership, plateaus and timings" begin
    for T in (Float32, Float64), N in (257, 4097, 65537)
        resources174(T, N)
    end
end
