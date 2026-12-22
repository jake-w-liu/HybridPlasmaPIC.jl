# Storage of particles on a backend, as far as it needs no accelerator.
using HybridPlasmaPIC, Test, Main.TestSupport
import HDF5 # Loads an extension that has no particle storage.

const COUNTERS = (:total_bytes, :free_bytes, :used_bytes, :cached_bytes, :reserved_bytes)

@testset "A memory report keeps counters that fit an Int" begin
    status = BackendMemoryStatus(
        :cpu,
        true,
        false;
        total_bytes = UInt16(100),
        free_bytes = Int8(25),
        used_bytes = big(75),
        reserved_bytes = Int128(typemax(Int)),
        note = SubString("telemetry", 2, 5),
    )
    @test map(name -> getproperty(status, name), COUNTERS) === (100, 25, 75, nothing, typemax(Int))
    @test (status.backend, status.device_available, status.pool_supported) == (:cpu, true, false)
    @test status.note == "elem"
    build(; counters...) =
        () -> BackendMemoryStatus(;
            backend = :cpu,
            device_available = true,
            pool_supported = false,
            counters...,
        )
    @test all(name -> getproperty(build()(), name) === nothing, COUNTERS)
    for name in COUNTERS
        check_inputs(
            "$name must be an integer byte count" => build(; name => 1.0),
            "$name must be nonnegative" => build(; name => -1),
            "$name exceeds Int range" => build(; name => big(typemax(Int)) + 1),
        )
    end
end

@testset "The memory pressure is the used share of the total" begin
    pressure(total, free, used) = memory_pressure(
        BackendMemoryStatus(
            :cpu,
            true,
            false;
            total_bytes = total,
            free_bytes = free,
            used_bytes = used,
        ),
    )
    @test pressure(nothing, 2, 3) === nothing
    @test pressure(0, 2, 3) === nothing
    @test pressure(100, nothing, nothing) === nothing
    @test pressure(100, 75, nothing) === 0.25
    @test pressure(100, 150, nothing) === 0.0
    @test pressure(100, 150, 25) === 0.25
    @test pressure(100, 0, 125) === 1.0
    @test pressure(typemax(Int), 0, typemax(Int)) === 1.0
end

@testset "Particles are copied between backends" begin
    ps = ParticleSet{2,Float32}(3; q = 2, m = 3)
    for (k, a) in enumerate((ps.x..., ps.v..., ps.weight, ps.id, ps.tag))
        a .= 10k .+ (1:3)
        @test particle_array_backend(a) === :cpu
    end
    @test particle_storage_backend(ps) === :cpu
    old = contents(ps)
    for copy_of in (copy_particles_to_backend(Val(:cpu), ps), copy_particles_to_host(ps))
        @test copy_of isa ParticleSet{2,Float32}
        @test isempty(differences(contents(copy_of), old))
        foreach(a -> fill!(a, 0), (copy_of.x..., copy_of.v..., copy_of.weight))
        foreach(a -> fill!(a, 0), (copy_of.id, copy_of.tag))
        @test isempty(differences(contents(ps), old))
    end
    whole(a) = view(a, :)
    window = ParticleSet{2,Float32}(
        map(whole, ps.x),
        map(whole, ps.v),
        whole(ps.weight),
        whole(ps.id),
        whole(ps.tag),
        ps.q,
        ps.m,
    )
    @test particle_storage_backend(window) === particle_array_backend(window.id) === :unknown
    @test isempty(differences(contents(copy_particles_to_host(window)), old))
    @test !backend_memory_status(window).device_available
    @test backend_memory_status(Val(:mixed)).backend === :mixed
    memory = backend_memory_status(ps)
    @test memory.backend === :cpu
    @test memory.used_bytes == memory.total_bytes - memory.free_bytes > 0
    @test prepare_gpu_backend!(Val(:cpu)) === nothing
    @test reclaim_backend_memory!(Val(:cpu)) === false
end

@testset "A backend that is not loaded names the package it needs" begin
    ps = ParticleSet{1,Float32}(1)
    for (key, needed) in ((:cuda, "load/import CUDA"), (:metal, "load/import Metal"))
        extension_loaded(Val(key)) && continue
        check_inputs(
            needed => () -> prepare_gpu_backend!(Val(key)),
            needed => () -> copy_particles_to_backend(Val(key), ps),
            needed => () -> backend_memory_status(Val(key)),
            needed => () -> reclaim_backend_memory!(Val(key)),
        )
        functions = filter(startswith("$(key)_") ∘ String, names(HybridPlasmaPIC))
        @test length(functions) > 9
        @testset "$name" for name in functions
            @test_throws needed getproperty(HybridPlasmaPIC, name)()
        end
    end
    check_inputs(
        "did not provide backend_memory_status" => () -> backend_memory_status(Val(:io)),
        "did not provide reclaim_backend_memory!" => () -> reclaim_backend_memory!(Val(:io)),
    )
end
