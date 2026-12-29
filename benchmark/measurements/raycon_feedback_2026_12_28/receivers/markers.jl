using HybridPlasmaPIC
@assert startswith(pathof(HybridPlasmaPIC), pwd())
@show VERSION pathof(HybridPlasmaPIC)
const original = only(ARGS) == "before"
using Test, Serialization
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
include(joinpath(pwd(), "test/models/support/heated_annulus.jl"))
include(joinpath(pwd(), "test/models/support/saved_states.jl"))
data = read("test/models/toroidal_annulus_ion_rf.jl", String)
include_string(@__MODULE__, match(r"(?s)const STEP, SITE.*?(?=function stepped)", data).match)
f =
    match(
        r"(?s)function first_kick\(heat = source\(\), dt = STEP\).*?(?=function split_dose)",
        data,
    ).match
f = replace(
    f,
    "dt = STEP)" => "dt = STEP; kwargs...)",
    "ion_rf_heating = heat)" => "ion_rf_heating = heat, kwargs...)",
)
include_string(@__MODULE__, f)
function make(material, extra)
    power = zeros(Q, 3, 5)
    power[2, 2] = RATE
    power[1, 1] = RATE / 3
    heat = H._TAHIonRFHeating{Float64}(
        H._tah_rf_geometry(ring()),
        3,
        2,
        3.0,
        5.0,
        power,
        Q(1),
        4RATE,
        Q(1 // 64),
        Q(1),
        nothing,
        LIMIT,
    )
    run = material ? first_kick(heat; particle_boundary = :specular) : first_kick(heat)
    step!(run..., STEP)
    extra && step!(run..., STEP / 8)
    return run
end
function forge(s)
    s = deepcopy(s)
    phase = s.ion_rf_phase
    @show phase.opening_pending[2, 2, :] phase.opening_pending[1, 1, :] phase.last_work.ideal
    @assert iszero(phase.last_work.ideal)
    for p in (phase.opening_pending, phase.pending)
        total = sum(p)
        p[2, 2, 1] += RATE * Q(STEP)
        p[1, 1, :] .-= (RATE / 3) * Q(STEP)
        @assert total == sum(p)
        @assert minimum(p) >= 0
    end
    @show phase.opening_pending[2, 2, :] phase.opening_pending[1, 1, :]
    return s
end
@testset "Marker pairs and partial exposure" for extra in (false, true), material in (false, true)
    run = make(material, extra)
    s = H._checkpoint_state(run...)
    changed = forge(s)
    mktempdir() do dir
        raw = joinpath(dir, "raw")
        archive = joinpath(dir, "archive")
        archive_run(archive, run...; rng_seed = 1)
        meta = H.load_run(archive).meta
        for data in (s, changed)
            H.save_run(archive, data, meta)
            serialize(raw, data)
            for (read, path) in ((load_checkpoint!, raw), (load_archive!, archive))
                dest = make(material, extra)
                if data === changed && !original
                    before = deepcopy(H._checkpoint_state(dest...))
                    @test_throws ArgumentError read(dest..., path)
                    @test isequal(
                        before.ion_rf_phase.pending,
                        H._checkpoint_state(dest...).ion_rf_phase.pending,
                    )
                else
                    read(dest..., path)
                    @test isequal(
                        data.ion_rf_phase.pending,
                        H._checkpoint_state(dest...).ion_rf_phase.pending,
                    )
                end
                println((;
                    extra,
                    material,
                    altered = data === changed,
                    read,
                    accepted = data !== changed || original,
                ))
            end
        end
    end
end
