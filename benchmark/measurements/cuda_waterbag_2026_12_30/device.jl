module WarmCUDA
using LinearAlgebra, Serialization, Test
using HybridPlasmaPIC
import CUDA
include("waterbag.jl")
include("observe.jl")
const W = Waterbag
const Obs = WarmMeasurement
const K = 12
BLAS.set_num_threads(1)
@assert Threads.nthreads() == BLAS.get_num_threads() == 1
@assert realpath(pathof(HybridPlasmaPIC)) == realpath(joinpath(pwd(), "src", "HybridPlasmaPIC.jl"))
@assert CUDA.functional() && CUDA.cuFFT.functional()
if !isnothing(Base.find_package("MPI"))
    import MPI
    @assert !MPI.Initialized()
end
CUDA.allowscalar(false)
println(
    "backend ",
    (;
        VERSION,
        threads = Threads.nthreads(),
        blas = BLAS.get_num_threads(),
        source = pathof(HybridPlasmaPIC),
        cuda = pkgversion(CUDA),
        driver = CUDA.driver_version(),
        runtime = CUDA.runtime_version(),
        device = CUDA.name(CUDA.device()),
        project = Base.active_project(),
    ),
)
flush(stdout)

gpu(x::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(x)
snap(st) = cuda_electrostatic_host_snapshot(st)
function setup(T, ::Val{D}, m, steps; empty = false) where {D}
    n = Obs.mesh(Val(D), m)
    p = ParticleSet{D,T}(empty ? 0 : prod(n) * K; q = T(W.q), m = T(W.mass))
    empty || Obs.initialize!(p, Val(D), m, K)
    row = ParticleSet{D,T}(
        map(gpu, p.x),
        map(gpu, p.v),
        gpu(p.weight),
        gpu(p.id),
        gpu(p.tag),
        p.q,
        p.m,
    )
    st = cuda_electrostatic_stepper(
        n,
        ntuple(_ -> T(W.L), D),
        row;
        dt = T(1 / steps),
        shape = PCS(),
        background_charge = W.background,
        relativistic_c = T(W.light),
        charge_sum = :signed_bins,
    )
    empty || init!(st)
    return st, p, row
end

function replay(st, T, m, steps, saved)
    ps = only(st.species)
    motion = only(st.motion)
    st.motion[1] = merge(motion, (; next = motion.u))
    try
        @test_throws ArgumentError step!(st)
    finally
        st.motion[1] = motion
    end
    @test isequal(snap(st), saved)
    wrapper = ParticleSet{1,T}(ps.x, ps.v, ps.weight, ps.id, ps.tag, ps.q, ps.m)
    st.species[1] = wrapper
    try
        @test_throws ArgumentError step!(st)
    finally
        st.species[1] = ps
    end
    @test isequal(snap(st), saved)
    mktempdir() do dir
        raw, arc, bad = (joinpath(dir, n) for n in ("raw", "archive", "broken"))
        save_checkpoint(raw, st)
        archive_run(arc, st; rng_seed = 260)
        modified = deepcopy(saved)
        modified.previous[1].u[2][1] += T(1 / 8)
        serialize(bad, modified)
        @test_throws ArgumentError load_checkpoint!(st, bad)
        @test isequal(snap(st), saved)
        step!(st)
        next = snap(st)
        for (loader, path) in ((load_checkpoint!, raw), (load_archive!, arc))
            other, _, owner = setup(T, Val(1), m, steps; empty = true)
            @test isempty(owner.weight)
            @test loader(other, path) === other
            @test only(other.species) === owner
            @test isequal(snap(other), saved)
            @test step!(other) === other
            @test isequal(snap(other), next)
        end
    end
end

function run_case(T, ::Val{D}, m, steps, z) where {D}
    GC.gc(true)
    CUDA.synchronize()
    st, p, owner = setup(T, Val(D), m, steps)
    @test only(st.species) === owner
    @test st.fields.rho isa CUDA.CuArray && only(st.motion).u[1] isa CUDA.CuArray
    initial = Obs.totals(snap(st))
    @test abs(initial.charge) < 32eps(T)
    timing = Float64[]
    cpu = Int[]
    gpu_bytes = Int[]
    for i = 1:steps
        if i <= 3
            step!(st)
        else
            r = CUDA.@timed begin
                step!(st)
                CUDA.synchronize()
            end
            push!(timing, r.time * 1e6)
            push!(cpu, r.cpu_bytes)
            push!(gpu_bytes, r.gpu_bytes)
        end
    end
    s = snap(st)
    @test s.step == steps && s.time == 1
    @test s.schema == 5 && s.phase === :synchronized_proper_integer
    @test only(st.species) === owner
    @test maximum(gpu_bytes) == 0
    @test sizeof(st.raw) == (T === Float32 ? 448 : 720) * m^D
    checks = Obs.check(p, initial, s, z, Val(D), m, K)
    println(
        "device ",
        (;
            T,
            D,
            m,
            steps,
            K,
            markers = length(p.weight),
            checks...,
            us = sort(timing)[cld(length(timing), 2)],
            host = maximum(cpu),
            device = maximum(gpu_bytes),
            bins = sizeof(st.raw),
        ),
    )
    flush(stdout)
    if D == 1 && m == 8 && steps == 32
        d = cuda_electrostatic_host_diagnostics(st)
        a = Obs.totals(s)
        @test abs(Float64(d.total_energy) / W.L - a.energy) < 1e-11
        @test maximum(abs, Float64.(d.particle_momentum) ./ W.L .- a.momentum) < 1e-11
        replay(st, T, m, steps, s)
    end
    return checks.e1
end

function main()
    dims = isempty(ARGS) ? [1, 2, 3] : parse.(Int, ARGS)
    @assert all(d -> 1 <= d <= 3, dims)
    @testset "Warm proper-velocity PCS on a physical device" for D in dims
        refs = W.references(D)
        cases = ((8, 4), (8, 8), (8, 16), (8, 32), (16, 32), (32, 32))
        models = Dict((m, t) => W.plane(D, m, t; K) for (m, t) in cases)
        @testset "$T D$D" for T in (Float32, Float64)
            results = Dict((m, t) => run_case(T, Val(D), m, t, models[m, t]) for (m, t) in cases)
            te = [abs(results[8, t] - refs.time) / W.A for t in (4, 8, 16)]
            me = [abs(results[m, 32] - refs.mesh) / W.A for m in (8, 16, 32)]
            time, mesh = W.orders(te), W.orders(me)
            println("orders ", (; T, D, te, me, time, mesh))
            flush(stdout)
            for p in (time..., mesh...)
                @test 1.7 < p < 2.2
            end
        end
    end
end
main()
end
