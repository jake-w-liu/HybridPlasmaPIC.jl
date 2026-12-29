using Statistics

function oscillator(T, n, n_sub)
    p = ParticleSet{3,T}(4prod(n); q = -1, m = 1)
    cells = CartesianIndices(n)
    for i in eachindex(p.weight)
        p.id[i] = i
        p.weight[i] = T(1 / 4)
        p.v[2][i] = T(1 / 8)
        for j = 1:3
            p.x[j][i] = cells[mod1(i, prod(n))][j] - 1
        end
    end
    st = cuda_implicit_empic(
        n,
        T.(n),
        resident(p);
        dt = T(1 / 8),
        n_sub,
        c = 2,
        background_charge = 1,
        nonlinear_atol = T === Float32 ? eps(T) / 8 : 64eps(T),
    )
    return init!(st)
end

function profile(st)
    measured = CUDA.@profile external = false step!(st)
    trace = measured.device
    copies = Dict{Tuple{String,Int},Int}()
    kernels = 0
    for i in eachindex(trace.name)
        name = strip(trace.name[i])
        if startswith(name, "[copy ")
            occursin("device to device", name) && continue
            key = (String(name), Int(trace.size[i]))
            copies[key] = get(copies, key, 0) + 1
        elseif !startswith(name, "[")
            kernels += 1
        end
    end
    @test kernels > 0 && st.latest.iterations == 2
    @test all(
        bytes <= 8 || (startswith(name, "[copy device to ") && bytes in (72, 3600)) for
        (name, bytes) in keys(copies)
    )
    @test sum(v for (k, v) in copies if k[2] == 3600) == st.n_sub
    @test sum(v for (k, v) in copies if k[2] == 72) <= (4 + st.latest.iterations) * st.n_sub
    bytes = sum(k[2] * v for (k, v) in copies)
    return (; kernels, bytes, copies = sort!(collect(copies); by = first))
end

function sample(st)
    r = CUDA.@timed step!(st)
    return (r.time, r.cpu_bytes, r.gpu_bytes, st.latest.iterations)
end

function measure(T, n, n_sub)
    st = oscillator(T, n, n_sub)
    for _ = 1:4
        sample(st)
    end
    trace = profile(st)
    GC.gc(true)
    data = map(_ -> sample(st), 1:15)
    med = ntuple(d -> median(x[d] for x in data), 4)
    @test all(row -> iszero(row[3]), data)
    s = snapshot(st)
    @test s.step == 20
    phase = 2s.step * n_sub * atan(1 / (16n_sub))
    @test maximum(abs, s.fields.E[2] .- sin(phase) / 8) < 100eps(T)
    @test maximum(abs, only(s.species).v[2] .- cos(phase) / 8) < 100eps(T)
    println((; T, n, n_sub, trace, med, data))
    flush(stdout)
    return trace.bytes
end

@testset "Work, transfers and warm device allocation" begin
    for T in (Float32, Float64), n_sub in (1, 2, 4)
        sizes = map(k -> measure(T, (k, k, k), n_sub), (9, 17))
        @test allequal(sizes)
        GC.gc(true)
        CUDA.reclaim()
    end
end
