# Make actual fixed and prescribed records with the old solver. On that
# release both pulses passed. Only one satisfies the Maxwell tolerance.
const history_directory = pop!(ARGS)
const historical_writer = ARGS == ["baseline"]
if historical_writer
    include("curl.jl")
    mkdir(history_directory)
else
    include("cross.jl")
end

module Previous
using HybridPlasmaPIC, Test
using Serialization: serialize, deserialize
import CUDA

resident(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
function plane(variable, divisor)
    p = ParticleSet{2,Float64}(0; q = 0, m = 1)
    vacuum = ParticleSet{2,Float64}(
        map(resident, p.x),
        map(resident, p.v),
        resident(p.weight),
        resident(p.id),
        resident(p.tag),
        p.q,
        p.m,
    )
    E = ntuple(_ -> zeros(3, 3), 3)
    E[3][:, 1] .= 1
    E[3][1, 2:3] .= eps() / divisor
    return cuda_implicit_empic(
        (3, 3),
        (3 * 0x1p-7, 3 * 0x1p58),
        vacuum;
        dt = 8,
        variable_dt = variable,
        c = 0x1p-32,
        E = map(resident, E),
    )
end

snapshot(st) = cuda_implicit_em_host_snapshot(st)
@testset "Previous CUDA spectral histories" begin
    for variable in (false, true), divisor in (64, 8)
        valid = divisor == 64
        key = joinpath(Main.history_directory, string(variable, "-", divisor))
        if Main.historical_writer
            st = step!(init!(plane(variable, divisor)))
            saved = snapshot(st)
            @test saved.schema === (variable ? 3 : 4)
            @test saved.latest.faraday <= 64eps()
            exact =
                Main.CurlSweep.direct(
                    st.fields,
                    saved.opening.fields.E[3],
                    st.g.L,
                    st.configuration.c,
                    st.dt,
                ) / eps()
            @test valid == (exact <= 64)
            println((; schema = saved.schema, divisor, reported = st.latest.faraday / eps(), exact))
            save_checkpoint(key * ".raw", st)
            archive_run(key * ".archive", st; rng_seed = 17)
            valid && serialize(key * ".reference", (saved, snapshot(step!(st))))
        else
            for (load!, suffix) in ((load_checkpoint!, ".raw"), (load_archive!, ".archive"))
                live = init!(plane(variable, 64))
                if valid
                    old, next = deserialize(key * ".reference")
                    @test load!(live, key * suffix) === live
                    @test isequal(snapshot(live), old)
                    @test isequal(snapshot(step!(live)), next)
                else
                    prior = snapshot(live)
                    @test_throws "Maxwell residual" load!(live, key * suffix)
                    @test isequal(snapshot(live), prior)
                end
            end
        end
    end
end
end
