# Fresh NVIDIA process only. The original drivers and limits are unchanged.
# Default covers the first classical crossing and node-loaded proper sheets.
# --tail extends centered TSC to 256 in D1/2, where D1 is expected to miss.
# --pairs runs opposite mobile charges with signed bins.
include("trajectory.jl")
@assert !haskey(ENV, "PMI_RANK")
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() ||
    error("A functional physical NVIDIA GPU and cuFFT are required")
CUDA.allowscalar(false)
@assert VERSION == v"1.13.5" && Threads.nthreads() == 1 && BLAS.get_num_threads() == 1
println((;
    VERSION,
    cuda = Base.pkgversion(CUDA),
    name = CUDA.name(CUDA.device()),
    package = pathof(HybridPlasmaPIC),
))
const N = 128
devrow(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
function gpurow(p::ParticleSet{D,T}) where {D,T}
    ParticleSet{D,T}(
        map(devrow, p.x),
        map(devrow, p.v),
        devrow(p.weight),
        devrow(p.id),
        devrow(p.tag),
        p.q,
        p.m,
    )
end
function runwave(::Val{D}, T, case, m, eta, shape; pair = false) where {D}
    n = ntuple(_ -> m, D)
    labels = (eta,)
    ref = particles(D, case, m, nameof(typeof(shape)), labels; N, pair)
    h = T(1 / N)
    rows = map(gpurow, fullrows(Val(D), T, case, m, eta, pair))
    proper = case !== :classical
    signed = pair || proper
    st = init!(
        cuda_electrostatic_stepper(
            n,
            ntuple(_ -> T(8), D),
            rows;
            dt = h,
            shape,
            background_charge = pair ? 0 : 1,
            charge_sum = signed ? :signed_bins : nothing,
            relativistic_c = proper ? 1 : nothing,
        ),
    )
    for i = 1:N-1
        step!(st)
    end
    CUDA.synchronize()
    trial = CUDA.@timed step!(st)
    CUDA.synchronize()
    s = cuda_electrostatic_host_snapshot(st)
    @test s.time == 1 && s.step == N
    @test length(s.species) == (pair ? 2 : 1)
    if signed
        @test s.schema == (proper ? 5 : 3)
        @test s.phase == (proper ? :synchronized_proper_integer : :synchronized_integer)
    end
    u = proper ? s.proper : nothing
    discrepancy = measured(s.species, u, m, eta, ref)
    @test maximum(discrepancy.errors) < (T === Float32 ? 6e-5 : 1e-9)
    if pair
        d = cuda_electrostatic_host_diagnostics(st)
        @test d.projected_gauss_error <= 64eps(T)
        @test d.electric_energy > 0
        @test abs(d.projected_mean_charge) <= 64eps(T)
        if proper
            @test d.total_energy_bounds[1] <= d.total_energy <= d.total_energy_bounds[2]
        end
        println((;
            D,
            T,
            case,
            m,
            shape,
            eta,
            pair,
            discrepancy,
            gauss = Float64(d.projected_gauss_error),
            seconds = trial.time,
            host_bytes = trial.cpu_bytes,
            device_bytes = trial.gpu_bytes,
        ))
        flush(stdout)
        return
    end
    refcont = exact(D, case, m, labels)
    @test maximum(err(refcont, continuum(sheet(D, case, m, labels)))) * AMP < 1e-12
    control = measured(s.species, u, m, eta, refcont)
    if !proper && eta == 0.5
        @test (control.wraps > 0) == (m >= 128)
    end
    println((;
        D,
        T,
        case,
        m,
        shape,
        eta,
        pair,
        control,
        discrepancy,
        seconds = trial.time,
        host_bytes = trial.cpu_bytes,
        device_bytes = trial.gpu_bytes,
    ))
    flush(stdout)
    return proper ? control.errors : control.errors[1:2]
end
function mesh(D, T, case, Ms)
    eta = case === :classical ? 0.5 : 0.0
    e = map(Ms) do m
        result = runwave(Val(D), T, case, m, eta, TSC())
        if m^D >= 2^17
            GC.gc(true)
            CUDA.reclaim()
        end
        result
    end
    for i = 1:length(e)-1
        p = order(e[i], e[i+1])
        println((; D, T, case, eta, meshes = (Ms[i], Ms[i+1]), p))
        @test within(p)
    end
    flush(stdout)
end
@testset "Additional Cartesian waves with matched TSC and signed pairs" begin
    if isempty(ARGS)
        for T in (Float32, Float64), D = 1:3, case in CASES
            mesh(D, T, case, case === :classical ? (8, 16, 32, 64, 128) : OTHERS)
        end
    elseif ARGS == ["--tail"]
        for T in (Float32, Float64), D = 1:2
            mesh(D, T, :classical, (128, 256))
        end
    elseif ARGS == ["--pairs"]
        for T in (Float32, Float64), D = 1:3, case in CASES, shape in (CIC(), TSC())
            runwave(Val(D), T, case, D == 1 ? 128 : 16, 0.5, shape; pair = true)
        end
    else
        error("Expected no arguments, --tail or --pairs")
    end
    println((; peak_bytes = Int(Sys.maxrss())))
end
