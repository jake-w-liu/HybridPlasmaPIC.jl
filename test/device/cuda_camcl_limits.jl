using HybridPlasmaPIC, Test
import CUDA

CUDA.functional() && CUDA.cuFFT.functional() || error("CAM-CL tests require CUDA and cuFFT")
CUDA.allowscalar(false)

@testset "CAM-CL half subdivision and magnetic average" begin
    ext = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
    device(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
    for (T, cartesian) in ((Float32, true), (Float64, true), (Float64, false))
        tiny = floatmin(T)
        h = prevfloat(4 * tiny)
        @test h / 2 / 2 == tiny && prevfloat(h) / 2 / 2 < tiny
        ps = ParticleSet{1,T}(
            (device(T.(0:3)),),
            ntuple(_ -> device(zeros(T, 4)), 3),
            device(ones(T, 4)),
            device(UInt64.(1:4)),
            device(zeros(UInt32, 4)),
            one(T),
            one(T),
        )
        model = HybridModel(IsothermalElectrons(zero(T)); nfloor = T(1 / 8))
        st = init_camcl!(
            cuda_camcl_stepper((4,), (T(4),), model, [ps]; dt = T(1 / 32), NB = 2, cartesian),
        )
        # The first saved receipt requires the exact positive-zero origin.
        s = HybridPlasmaPIC._checkpoint_state(st)
        bad = (; s..., core = (; s.core..., time = -zero(T)))
        @test_throws ArgumentError HybridPlasmaPIC._restore_checkpoint_state!(st, bad)
        @test isequal(s, cuda_camcl_host_snapshot(st))
        @test_throws ArgumentError step_camcl!(st, prevfloat(h))
        @test step_camcl!(st, h) === st
        @test step_camcl!(st, h) === st
        s = HybridPlasmaPIC._checkpoint_state(st)
        @test s.receipt.opening_time === h
        @test s.receipt.bootstrap === :persistent
        @test HybridPlasmaPIC._restore_checkpoint_state!(st, s) === st
        @test isequal(s, cuda_camcl_host_snapshot(st))
        @test step_camcl!(st) === st
        s = HybridPlasmaPIC._checkpoint_state(st)
        @test s.receipt.opening_time === h + h
        @test s.receipt.bootstrap === :substep_change
        # The preceding tiny interval cannot have had the new substep.
        bad = (; s..., receipt = (; s.receipt..., bootstrap = :persistent))
        @test_throws ArgumentError HybridPlasmaPIC._restore_checkpoint_state!(st, bad)
        @test isequal(s, cuda_camcl_host_snapshot(st))
        # The last interval absorbs a tiny preceding clock. A time less
        # than the minimum two-step clock still cannot be the opening.
        receipt = (; s.receipt..., opening_time = prevfloat(h + h))
        bad = (; s..., receipt)
        @test_throws ArgumentError HybridPlasmaPIC._restore_checkpoint_state!(st, bad)
        @test isequal(s, cuda_camcl_host_snapshot(st))

        # Exercise private proposals with a nonzero sum of one
        # representable unit, exact cancellation, and an overflowing sum.
        ext._ch_scope(st.core) do
            pair = st.candidate.pair
            ext._cc_seed_pair!(pair, st.fields.B)
            function average(a, b)
                fill!(pair.lead[2], a)
                fill!(pair.lag[2], b)
                ext._ch_launch!(
                    st.core,
                    "CAM-CL pair mean",
                    ext._cc_output!,
                    length(st.drift_work),
                    pair.output,
                    st.drift_work,
                    st.amplitude_work,
                    pair.lead,
                    pair.lag,
                )
                return Array(pair.output[2])
            end
            @test_throws ArgumentError average(nextfloat(tiny), -tiny)
            @test_throws ArgumentError average(-nextfloat(tiny), tiny)
            @test all(iszero, average(tiny, -tiny))
            @test all(==(floatmax(T)), average(floatmax(T), floatmax(T)))
        end
        @test isequal(s, cuda_camcl_host_snapshot(st))

        # At step two the preceding duration is known. A ratio of 3.25
        # cannot come from any integer number of preceding subcycles.
        @test init_camcl!(st) === st
        @test step_camcl!(st, T(13 / 256)) === st
        @test step_camcl!(st) === st
        s = HybridPlasmaPIC._checkpoint_state(st)
        @test s.receipt.opening_time / s.receipt.sub_dt == 3.25
        bad = (; s..., receipt = (; s.receipt..., bootstrap = :persistent))
        @test_throws ArgumentError HybridPlasmaPIC._restore_checkpoint_state!(st, bad)
        @test isequal(s, cuda_camcl_host_snapshot(st))

        # A legal explicit interval must also work as the constructor default.
        make(dt) = cuda_camcl_stepper((4,), (T(4),), model, ps; dt, NB = 2, cartesian)
        @test_throws ArgumentError make(prevfloat(h))
        @test_throws ArgumentError cuda_hybrid_stepper((4,), (T(4),), model, ps; dt = h, NB = 2)
        runner = init_camcl!(make(h))
        @test step_camcl!(runner) === runner
        @test HybridPlasmaPIC._checkpoint_state(runner).receipt.sub_dt === h / 2
    end
end

@testset "A constant axial field has zero CAM-CL divergence on a prime grid" begin
    n, bx = 53, 0x1p52
    device(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
    ps = ParticleSet{1,Float64}(
        (device(Float64.(0:n-1)),),
        ntuple(_ -> device(zeros(n)), 3),
        device(fill(bx, n)),
        device(UInt64.(1:n)),
        device(zeros(UInt32, n)),
        1.0,
        1.0,
    )
    B = map(device, (fill(bx, n), zeros(n), zeros(n)))
    model = HybridModel(IsothermalElectrons(0.0))
    for cartesian in (false, true)
        st = init_camcl!(
            cuda_camcl_stepper((n,), (Float64(n),), model, ps; dt = 0x1p-55, B, cartesian),
        )
        for stage = 0:1
            stage == 1 && step_camcl!(st)
            d = cuda_camcl_host_diagnostics(st)
            @test d.step == stage
            @test iszero(d.divergence_max) && iszero(d.divergence_l2)
            @test d.energy.magnetic == n * bx^2 / 2
        end
    end
end
