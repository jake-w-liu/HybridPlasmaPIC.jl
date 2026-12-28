using Random
function means!(out, digits, counts)
    p = (CUDA.blockIdx().x - 1) * CUDA.blockDim().x + CUDA.threadIdx().x
    if p <= length(out)
        @inbounds out[p] = X._cpem_mean!(view(digits, :, p), 1, counts[p])
    end
    return nothing
end
function mean_trials()
    rng = MersenneTwister(0x179)
    nums = BigInt[]
    counts = Int[]
    for n in (3, 5, 7, 9, 15, 27, 35, 127, 1023, 8193, 23860929)
        for k in (
                52,
                53,
                54,
                56,
                63,
                71,
                72,
                73,
                82,
                101,
                105,
                126,
                127,
                128,
                129,
                452,
                716,
                768,
                1074,
                1188,
                1473,
            ),
            sign in (-1, 1)

            scale = big(1) << k
            for m in (-1, 0, 1)
                push!(nums, sign * ((scale + (scale >> 53)) * n + m))
                push!(counts, n)
            end
            for j = 1:7
                push!(nums, sign * rand(rng, scale:2scale-1))
                push!(counts, n)
            end
        end
    end
    digits = zeros(Int64, 9 * 90, length(nums))
    for (j, z) in enumerate(nums)
        a = abs(z)
        for k = 0:89
            digits[1+9k, j] = Int(sign(z) * (a & 0xffffff))
            a >>= 24
        end
        # Add carry-balanced pairs so both physical digit signs occur.
        for k = 1:63
            c = rand(rng, -500:500)
            digits[1+9(k-1), j] += c << 24
            digits[1+9k, j] -= c
        end
    end
    dest = CUDA.zeros(Float64, length(nums))
    gd, gc = dev(digits), dev(counts)
    CUDA.@cuda threads = 128 blocks = cld(length(nums), 128) means!(dest, gd, gc)
    out = Array(dest)
    values = setprecision(BigFloat, 1800) do
        [Float64(ldexp(BigFloat(a), -1074) / n) for (a, n) in zip(nums, counts)]
    end
    diff = findall(i -> !isequal(values[i], out[i]), eachindex(nums))
    println((; tested = length(nums), errors = length(diff)))
    for j in Iterators.take(diff, 5)
        println((; j, raw = nums[j], n = counts[j], value = values[j], on_device = out[j]))
    end
    @test isempty(diff)
end
function vacuum(T, q, m; variable_dt = true, dt = 1)
    p = ParticleSet{1,T}(0; q, m)
    return init!(cuda_implicit_empic((3,), (T(3),), dev(p); dt, variable_dt))
end
function variation(T)
    for (q, m) in (
        (one(T), one(T)),
        (zero(T), T(7)),
        (T(-3), T(7)),
        (nextfloat(T(2.0^-79)), one(T)),
        (prevfloat(T(2.0^81)), one(T)),
    )
        st = vacuum(T, q, m)
        L, H = st.configuration.duration_bounds
        allowed(h) = begin
            k = Float64(Rational{BigInt}(q) * Rational{BigInt}(h) / (2Rational{BigInt}(m)))
            return 2.0^-80 <= h <= 2.0^80 && (q == 0 || 2.0^-80 <= abs(k) <= 2.0^80)
        end
        @test allowed(L) && allowed(H)
        @test !allowed(prevfloat(L)) && !allowed(nextfloat(H))
        for h in (L, H)
            init!(st)
            step!(st; dt = h)
            @test snapshot(st).interval === (start = zero(T), prior = 0, dt = h)
        end
        current = snapshot(st)
        for bad in (prevfloat(L), nextfloat(H), -L, T(Inf), T(NaN), -0.1)
            @test_throws ArgumentError step!(st; dt = bad)
            @test isequal(snapshot(st), current)
        end
    end
    st = vacuum(T, 1, 1)
    step!(st; dt = T(2.0^80))
    current = snapshot(st)
    @test_throws ArgumentError step!(st; dt = T(1))
    @test isequal(snapshot(st), current)
    step!(st; dt = T(2.0^79))
    valid = snapshot(st)
    mktempdir(@__DIR__) do dir
        path = joinpath(dir, "file")
        for bad in (
            (;
                valid...,
                time = T(2.0^80),
                interval = (; valid.interval..., start = T(2.0^80), dt = T(1)),
            ),
            (;
                valid...,
                time = T(2.0^-79),
                step = 3,
                interval = (start = T(2.0^-80), prior = 2, dt = T(2.0^-80)),
            ),
        )
            serialize(path, bad)
            @test_throws ArgumentError load_checkpoint!(st, path)
            @test isequal(snapshot(st), valid)
        end
    end
end
function compatibility(T)
    n = (3,)
    p = ParticleSet{1,T}(3; q = -1, m = 1)
    p.x[1] .= 0:2
    p.v[2] .= 1 / 8
    p.weight .= 1
    generate() = cuda_implicit_empic(n, T.(n), dev(p); dt = 1 / 8, background_charge = 1)
    origin = snapshot(init!(generate()))
    mktempdir(@__DIR__) do dir
        for schema in (1, 2, 4)
            raw, archive = joinpath(dir, "raw$schema"), joinpath(dir, "saved$schema")
            state = schema == 4 ? origin : Base.structdiff(origin, (; spectral_mean = nothing))
            schema == 1 && (state = Base.structdiff(state, (; relaxation = nothing)))
            state = (; state..., schema)
            serialize(raw, state)
            st = load_checkpoint!(generate(), raw)
            @test isequal(snapshot(st), state)
            for j = 1:4
                a = snapshot(step!(st))
                @test a.schema == schema
                phi = 2j * atan(1 / 16)
                @test maximum(abs, a.species[1].v[2] .- cos(phi) / 8) <= 32eps(T)
                @test maximum(abs, a.fields.E[2] .- sin(phi) / 8) <= 32eps(T)
            end
            save_checkpoint(raw, st)
            archive_run(archive, st; rng_seed = 179)
            previous = snapshot(st)
            next = snapshot(step!(st))
            for (f, file) in ((load_checkpoint!, raw), (load_archive!, archive))
                copy = f(generate(), file)
                @test isequal(snapshot(copy), previous)
                @test isequal(snapshot(step!(copy)), next)
                @test snapshot(init!(copy)).schema == 4
            end
        end
    end
end
function lifetime(T)
    n = (3,)
    p = ParticleSet{1,T}(3; q = -1, m = 1)
    p.x[1] .= 0:2
    p.v[2] .= 1 / 8
    p.weight .= 1
    live = dev(p)
    st = init!(cuda_implicit_empic(n, T.(n), live; dt = 1 / 8, background_charge = 1))
    current = snapshot(step!(st))
    st.busy[] = true
    try
        for f in (step!, init!, snapshot, cuda_implicit_em_host_diagnostics)
            @test_throws ArgumentError f(st)
            @test st.busy[]
        end
    finally
        st.busy[] = false
    end
    prior = live.v
    live.v = (prior[1], prior[1], prior[3])
    @test_throws ArgumentError init!(st)
    @test_throws ArgumentError step!(st)
    live.v = (prior[1], copy(prior[2]), prior[3])
    @test_throws ArgumentError step!(st)
    live.v = prior
    @test isequal(snapshot(st), current)
    before = deepcopy(current)
    current.fields.E[1][1] = T(NaN)
    current.species[1].weight[1] = T(Inf)
    @test isequal(snapshot(st), before)
    stream = CUDA.stream()
    context = CUDA.context()
    ptrs = Set{UInt}()
    expected =
        Set(UInt(pointer(x)) for x in (live.x[1], st.motion[1].x[1], st.motion[1].opening.x[1]))
    for i = 1:25
        step!(st)
        push!(ptrs, UInt(pointer(live.x[1])))
        @test CUDA.stream() == stream && CUDA.context() == context && !st.busy[]
    end
    @test ptrs == expected
    bytes = @allocated for i = 1:16
        step!(st)
    end
    seconds = @elapsed for i = 1:32
        step!(st)
    end
    forces = st.latest
    println((;
        T,
        positions = length(ptrs),
        hostbytes = bytes ÷ 16,
        ms = seconds * 1000 / 32,
        trials = forces.iterations,
    ))
    @test all(isfinite, forces.work)
    @test sum(cuda_implicit_em_host_diagnostics(st).defects) == forces.work[1] + forces.work[5]
    function livebytes()
        CUDA.synchronize()
        GC.gc(true)
        CUDA.reclaim()
        CUDA.synchronize()
        CUDA.used_memory()
    end
    mktempdir(@__DIR__) do dir
        file = joinpath(dir, "continuation")
        state = snapshot(st)
        samples = Int[]
        for checkpoint = 1:9
            save_checkpoint(file, st)
            load_checkpoint!(st, file)
            @test isequal(snapshot(st), state)
            isodd(checkpoint) && push!(samples, livebytes())
        end
        println((; T, replayed_gpu_live = samples))
        @test maximum(samples) - minimum(samples) < 1 << 20
    end
end
@testset "Hardware controls" begin
    @testset "Mean quotient" begin
        mean_trials()
    end
    for T in (Float32, Float64)
        @testset "Interval boundaries $T" begin
            variation(T)
        end
        @testset "Replay $T" begin
            compatibility(T)
        end
        @testset "Storage $T" begin
            lifetime(T)
        end
        flush(stdout)
    end
end
