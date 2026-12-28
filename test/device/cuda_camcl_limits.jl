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
    end
end
