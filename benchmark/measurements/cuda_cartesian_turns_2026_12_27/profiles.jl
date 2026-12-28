using HybridPlasmaPIC, Test, LinearAlgebra, Serialization
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("physical GPU required")
CUDA.allowscalar(false)
import MPI
@assert !MPI.Initialized() && BLAS.get_num_threads() == 1
println(
    "GPU ",
    CUDA.name(CUDA.device()),
    " Julia ",
    VERSION,
    " CUDA.jl ",
    pkgversion(CUDA),
    " T ",
    Threads.nthreads(),
    " blas ",
    BLAS.get_num_threads(),
)
device(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
device(p::ParticleSet{D,T}) where {D,T} = ParticleSet{D,T}(
    map(device, p.x),
    map(device, p.v),
    device(p.weight),
    device(p.id),
    device(p.tag),
    p.q,
    p.m,
)
initial_ctx, initial_stream = CUDA.context(), CUDA.stream()
using Random
function existing_archive()
    rng = Xoshiro(1234)
    p = ParticleSet{1,Float32}(512; q = 0)
    p.x[1] .= rand(rng, Float32, 512)
    p.v[1] .= 0.2f0 .* (rand(rng, Float32, 512) .- 0.5f0)
    return init!(
        cuda_electrostatic_stepper(
            (8,),
            (1.0f0,),
            device(p);
            dt = 0.03f0,
            shape = NGP(),
            charge_sum = :signed_bins,
            relativistic_c = 16.0f0,
        ),
    )
end
function ordinary(mode, dir)
    raw = joinpath(dir, "ordinary.chk")
    archive = joinpath(dir, "ordinary.run")
    expected = joinpath(dir, "ordinary.check")
    st = step!(existing_archive())
    state = cuda_electrostatic_host_snapshot(st)
    if mode == "write"
        mkpath(dir)
        save_checkpoint(raw, st)
        archive_run(archive, st; rng_seed = 1234)
        serialize(expected, (state, cuda_electrostatic_host_snapshot(step!(st))))
        return
    end
    @assert mode in ("read", "cross")
    before, after = deserialize(expected)
    @testset "Ordinary Float32 proper-velocity steps" begin
        if mode == "cross"
            @test before.runtime.cuda == before.runtime.cufft == "6.4.1"
            @test before.runtime == after.runtime
            meta = (;
                before.runtime...,
                cuda = string(Base.pkgversion(CUDA)),
                cufft = string(Base.pkgversion(CUDA.cuFFT)),
            )
            @test before.runtime.cuda != meta.cuda
            println((; writer = before.runtime, reader = meta))
            before = (; before..., runtime = meta)
            after = (; after..., runtime = meta)
        end
        @test isequal(before, state)
        for (restore!, file) in ((load_checkpoint!, raw), (load_archive!, archive))
            target = restore!(existing_archive(), file)
            @test isequal(before, cuda_electrostatic_host_snapshot(target))
            @test isequal(after, cuda_electrostatic_host_snapshot(step!(target)))
        end
    end
end
function transfer_record(st, d)
    step!(st)
    before = CUDA.@timed step!(st)
    after = CUDA.@timed step!(st)
    r = (CUDA.@profile external = false step!(st)).device
    counts = Dict{Tuple{String,Int},Int}()
    for i in eachindex(r.name)
        nm = String(strip(r.name[i]))
        startswith(nm, "[copy ") || continue
        key = (nm, Int(r.size[i]))
        counts[key] = get(counts, key, 0) + 1
    end
    @test !isempty(counts)
    @test all(k -> (first(k) == "[copy device to device memory]" || last(k) <= 64), keys(counts))
    println((;
        d,
        T = typeof(st.time),
        n = st.g.n,
        copies = counts,
        cpu_bytes = (before.cpu_bytes, after.cpu_bytes),
        gpu_bytes = (before.gpu_bytes, after.gpu_bytes),
        ms = after.time * 1000,
    ))
    flush(stdout)
end
function test_restart(st, snapshot, build)
    mktempdir() do tmp
        saved = snapshot(st)
        raw, arc = joinpath(tmp, "probe.chk"), joinpath(tmp, "probe.run")
        save_checkpoint(raw, st)
        archive_run(arc, st; rng_seed = 1)
        expected = snapshot(step!(st))
        for (restore!, file) in ((load_checkpoint!, raw), (load_archive!, arc))
            fresh = build()
            @test isempty(first(fresh.species).weight)
            restore!(fresh, file)
            @test isequal(saved, snapshot(fresh))
            @test isequal(expected, snapshot(step!(fresh)))
            bad = deepcopy(saved)
            bad.fields.E[1][1] += 0.25
            serialize(joinpath(tmp, "invalid.chk"), bad)
            @test_throws ArgumentError load_checkpoint!(fresh, joinpath(tmp, "invalid.chk"))
            @test isequal(expected, snapshot(fresh))
            @test step!(fresh) === fresh
            @test initial_ctx == CUDA.context() && initial_stream == CUDA.stream()
        end
    end
end
function es_analytic(T, N)
    # Charge includes an oblique plane wave and an independent Nyquist x/y wave.
    # The mixed mode has zero x derivative and a finite y derivative.
    n = (8, 5, 6)
    L = T.((4, 5, 9))
    k = 2pi .* (1 / 4, -1 / 5, 1 / 9)
    k2 = sum(abs2, k)
    dx = L ./ n
    p = ParticleSet{3,T}(prod(n))
    electric = zeros(3, prod(n))
    h = T(1 / N)
    c = T(0.125)
    for (j, I) in enumerate(CartesianIndices(n))
        cell = Tuple(I) .- 1
        phi = 2pi * (cell[1] / 8 - cell[2] / 5 + cell[3] / 6)
        theta = 2pi * cell[2] / 5
        parity = (-1)^cell[1]
        rho = 0.25cos(phi) + 0.0625parity * cos(theta)
        p.weight[j] = prod(dx) * (1 + rho)
        for d = 1:3
            p.x[d][j] = (cell[d] + 1 / 16) * dx[d]
            electric[d, j] =
                0.25k[d] * sin(phi) / k2 + (d == 2 ? 0.0625parity * sin(theta) / (2pi / 5) : 0)
        end
    end
    create(p) = cuda_electrostatic_stepper(
        n,
        L,
        device(p);
        dt = h,
        shape = NGP(),
        charge_sum = :signed_bins,
        relativistic_c = c,
        background_charge = -1,
    )
    st = init!(create(p))
    start = cuda_electrostatic_host_snapshot(st)
    @test maximum(d -> maximum(abs, vec(start.fields.E[d]) .- electric[d, :]), 1:3) < 8eps(T)
    for _ = 1:N
        step!(st)
    end
    finish = cuda_electrostatic_host_snapshot(st)
    @test isequal(finish.fields, start.fields)
    report = cuda_electrostatic_host_diagnostics(st)
    @test report.projected_gauss_error < 8eps(T)
    row = only(finish.species)
    xerr = verr = 0.0
    for j in eachindex(p.weight)
        gamma = sqrt(1 + sum(abs2, electric[:, j]) / Float64(c)^2)
        for d = 1:3
            goalx = p.x[d][j] + electric[d, j] / (1 + gamma)
            miss = row.x[d][j] - goalx
            xerr = max(xerr, abs(miss - L[d] * round(miss / L[d])))
            verr = max(verr, abs(row.v[d][j] - electric[d, j] / gamma))
        end
    end
    @test verr < 8eps(T)
    println((; T, N, xerr, verr, gauss = Float64(report.projected_gauss_error)))
    flush(stdout)
    if N == 8
        test_restart(st, cuda_electrostatic_host_snapshot, () -> create(ParticleSet{3,T}(0)))
        transfer_record(st, :ES)
    end
    return xerr
end
function rot_analytic(T, N)
    n = (8, 8)
    L = T.(n)
    B = map(device, (ones(T, n), zeros(T, n), zeros(T, n)))
    model = HybridModel(IsothermalElectrons(T(0.25)); nfloor = 1.0f-5)
    p = ParticleSet{2,T}(prod(n) * 2)
    for (j, I) in enumerate(CartesianIndices(n)), w = 1:2
        u = 2j - 2 + w
        p.v[2][u] = T((-1)^w / 8)
        p.weight[u] = T(0.5)
        p.x[1][u] = I[1] - 1 + 1 / 8
        p.x[2][u] = I[2] - 1 + 1 / 8
    end
    h = T(1 / N)
    create(p) = cuda_hybrid_stepper(n, L, model, device(p); dt = h, B, shape = NGP())
    st = init!(create(p))
    for _ = 1:N
        step!(st)
    end
    s = cuda_hybrid_host_snapshot(st)
    @test all(==(one(T)), s.fields.n)
    @test all(a -> all(iszero, a), s.fields.E)
    @test all(a -> all(iszero, a), s.fields.J)
    row = only(s.species)
    xerr = maximum(abs, row.x[2] .- (p.x[2] .+ p.v[2] .* sin(1.0)))
    verr = max(
        maximum(abs, row.v[2] .- p.v[2] .* cos(1.0 - h / 2)),
        maximum(abs, row.v[3] .+ p.v[2] .* sin(1.0 - h / 2)),
    )
    println((; T, N, xerr, verr))
    flush(stdout)
    if N == 8
        test_restart(st, cuda_hybrid_host_snapshot, () -> create(ParticleSet{2,T}(0)))
        transfer_record(st, :hybrid)
        @test step!(st; dt = h / 2) === st
        @test st.last_dt == h / 2
    end
    return verr
end
if isempty(ARGS)
    @testset "Analytic $f $T" for f in (es_analytic, rot_analytic), T in (Float32, Float64)
        err = [f(T, n) for n in (4, 8, 16)]
        orders = log2.(err[1:2] ./ err[2:3])
        @test all(1.8 .< orders .< 2.2)
        println((; f, T, orders))
        flush(stdout)
    end
else
    ordinary(ARGS...)
end
