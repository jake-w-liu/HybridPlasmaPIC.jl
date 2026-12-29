using HybridPlasmaPIC, Test, Serialization, LinearAlgebra
import CUDA, MPI
@assert VERSION >= v"1.13" &&
        !MPI.Initialized() &&
        !haskey(ENV, "PMI_RANK") &&
        Threads.nthreads() == BLAS.get_num_threads() == 1
CUDA.functional() && CUDA.cuFFT.functional() || error("physical NVIDIA device required")
CUDA.allowscalar(false)
@show VERSION Base.pkgversion(CUDA) CUDA.name(CUDA.device()) pathof(HybridPlasmaPIC)
@assert startswith(pathof(HybridPlasmaPIC), joinpath(pwd(), "src"))
function device(x::Vector{T}) where {T}
    CUDA.CuArray{T,1,CUDA.DeviceMemory}(x)
end
snapshot(st) = cuda_hybrid_host_snapshot(st)
function make()
    p = ParticleSet{1,Float32}(64)
    p.id .= eachindex(p.weight)
    p.x[1] .= 0:63
    row = ParticleSet{1,Float32}(
        map(device, p.x),
        map(device, p.v),
        device(p.weight),
        device(p.id),
        device(p.tag),
        p.q,
        p.m,
    )
    init!(
        cuda_hybrid_stepper(
            (64,),
            (64.0f0,),
            HybridModel(IsothermalElectrons(0.0f0)),
            row;
            dt = 0.125f0,
            shape = CIC(),
            particle_coordinates = :compensated,
        ),
    )
end
function roundtrip(directory, version)
    home = joinpath(only(ARGS), directory * "-" * version)
    ref = deserialize(joinpath(home, "reference"))
    @test ref.saved.runtime.cuda == version
    for (reader, file) in ((load_checkpoint!, "raw"), (load_archive!, "archive"))
        st = make()
        @test length(only(st.species).weight) == 64
        reader(st, joinpath(home, file))
        s = snapshot(st)
        @test length(only(st.species).weight) == 256
        @test s.runtime.cuda == s.runtime.cufft == string(Base.pkgversion(CUDA))
        normalize(u) = (; u..., runtime = (; u.runtime..., cuda = version, cufft = version))
        @test isequal(normalize(s), ref.saved)
        # Prove an alias error has no effect on accepted arrays, even with a
        # different population count and renewed phase storage.
        w = only(st.motion)
        st.motion[1] = merge(w, (offsets = (; w.offsets..., proposed = w.offsets.accepted),))
        try
            @test_throws ArgumentError step!(st)
        finally
            st.motion[1] = w
        end
        @test isequal(snapshot(st), s)
        @test isequal(normalize(snapshot(step!(st))), ref.nxt)
    end
    println((; directory, version, reader = string(Base.pkgversion(CUDA))))
end
function check_transfers()
    st = make()
    load_checkpoint!(st, joinpath(only(ARGS), "post-6.6.0", "raw"))
    step!(st)
    CUDA.synchronize()
    trace = (CUDA.@profile external = false step!(st)).device
    copies = Dict{Tuple{String,Int},Int}()
    for i in eachindex(trace.name)
        name = String(strip(trace.name[i]))
        startswith(name, "[copy ") || continue
        key = (name, Int(trace.size[i]))
        copies[key] = get(copies, key, 0) + 1
    end
    external =
        [bytes for ((name, bytes), k) in copies if !occursin("device to device", lowercase(name))]
    @show copies
    @test !isempty(external) && maximum(external) <= 24
end
@testset "Fresh-process cross-version replay and changing marker count" begin
    for writer in ("pre", "post"), v in ("6.4.1", "6.6.0")
        roundtrip(writer, v)
    end
end
@testset "Transfers during one compensated step" check_transfers()
