include("../setup.jl")
const K = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
device(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
function make(T, case, budget)
    p = ParticleSet{2,T}(0; q = 0, m = 1)
    ions = ParticleSet{2,T}(
        map(device, p.x),
        map(device, p.v),
        device(p.weight),
        device(p.id),
        device(p.tag),
        p.q,
        p.m,
    )
    E = ntuple(_ -> zeros(T, 3, 3), 3)
    if case === :wave
        E[3] .= 1
        E[3][1, :] .= 2
        h = 1
        L = (T(3), T(3 * 0x1p65))
        c = T(T === Float32 ? 0x1p-8 : 0x1p-15)
    else
        E[3][1, :] .= eps(T) / 8
        E[3][:, 1] .= eps(T) / eps(Float64)
        h = 8
        L = (T(3 * 0x1p-7), T(3 * 0x1p38))
        c = T(T === Float32 ? 0x1p-20 : 0x1p-32)
    end
    init!(
        cuda_implicit_empic(
            (3, 3),
            L,
            ions;
            c,
            E = map(device, E),
            dt = h,
            max_iterations = budget,
        ),
    )
end
function trial(T, case, budget, earlier)
    st = make(T, case, budget)
    before = cuda_implicit_em_host_snapshot(st)
    try
        if earlier
            K._cpem_with_state(st) do
                K._cpem_boundary(st, st.species)
                K._cpem_publish!(st, K._cpem_advance(st, st.dt; historical = true), st.dt)
            end
        else
            step!(st)
        end
    catch err
        err isa ArgumentError || rethrow()
        @test isequal(before, cuda_implicit_em_host_snapshot(st))
        println((; T, case, budget, earlier, err.msg))
        return nothing
    end
    r = st.latest
    @test maximum((r.ampere, r.faraday)) <= 64eps(T)
    @test maximum((r.gauss, r.magnetic_divergence, r.continuity)) <= 256eps(T)
    after = cuda_implicit_em_host_snapshot(st)
    @test isequal(after, cuda_implicit_em_host_snapshot(step!(st; dt = 0)))
    println((; T, case, budget, earlier, after.schema, r.iterations, r.ampere, r.faraday))
    return after
end
@testset "Vacuum field comparisons at fixed iteration budgets" begin
    for T in (Float32, Float64), case in (:wave, :pulse), budget in (1, 2)
        prior = trial(T, case, budget, true)
        current = trial(T, case, budget, false)
        @test prior === nothing || current !== nothing
        @test budget < 2 || current !== nothing
        if case === :wave
            @test current.latest.iterations == 1
            @test isequal(prior.fields, current.fields)
            @test isequal(prior.latest, current.latest)
        elseif budget == 2
            @test current.latest.iterations == 2 && current.schema == 7
            @test !iszero(current.fields.B[2][2, 2])
        end
        flush(stdout)
    end
end
