module ReceiverFiles
using Test, HybridPlasmaPIC, Serialization
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
data = read("test/raycon/annulus_feedback.jl", String)
for r in (
    r"(?s)function setup\(ions.*?(?=@testset)",
    r"(?s)const PLAIN = setup.*?(?=@testset)",
    r"(?s)function plasma\(.*?(?=@testset)",
)
    include_string(@__MODULE__, match(r, data).match)
end
include(joinpath(pwd(), "test/models/support/saved_states.jl"))
function trial(mode, policy)
    case = mode === ions ? PLAIN : setup(HALVES...)
    heat = mode(case; launch_energy = POWER * STEP, deposition = policy)
    pe = Float64(Q(HEAT[1]) / KELVIN)
    function fresh()
        ns = mode === ions ? 1 : 2
        species = [beams(case, 1, 1, 1 / ns, pe) for _ = 1:ns]
        p = first(species)
        half = case.mesh.dx[3] / 2
        p.weight[.!(half .< p.x[3] .< case.mesh.L[3] - half)] .= 0
        return plasma(case, species, pe; ion_rf_heating = heat)
    end
    function change(saved)
        history = saved.ion_rf_phase
        if mode === joint
            phase = first(history.receivers)
            prior = first(first(history.opening.receivers))
            path = (:ion_rf_phase, :receivers, 1)
        else
            phase = history.receiver
            prior = history.opening[1]
            path = (:ion_rf_phase, :receiver)
        end
        @test prior > 0 && iszero(phase.last_work.ideal) && phase.opening_pending == phase.pending
        pending = zeros(Q, size(phase.pending))
        pending[:, :, 1] .= prior / (2length(pending))
        changed = put(pending, path..., :opening_pending)(saved)
        changed = put(copy(pending), path..., :pending)(changed)
        return put(prior - sum(pending), path..., :opening_work, :ideal)(changed)
    end
    mktempdir() do dir
        run = fresh()
        step!(run..., STEP)
        step!(run..., STEP)
        saved = H._checkpoint_state(run...)
        changed = change(saved)
        raw = joinpath(dir, "raw")
        archive = joinpath(dir, "archive")
        archive_run(archive, run...; rng_seed = 1)
        meta = H.load_run(archive).meta
        for state in (saved, changed)
            serialize(raw, state)
            H.save_run(archive, state, meta)
            for (reader, path) in ((load_checkpoint!, raw), (load_archive!, archive))
                dest = fresh()
                if state === saved
                    reader(dest..., path)
                    @test same(H._checkpoint_state(dest...), state)
                elseif only(ARGS) == "before"
                    reader(dest..., path)
                    @test same(H._checkpoint_state(dest...), state)
                else
                    baseline = H._checkpoint_state(dest...)
                    @test_throws "more release intervals" reader(dest..., path)
                    @test same(H._checkpoint_state(dest...), baseline)
                end
            end
        end
    end
    println((; mode, policy))
    flush(stdout)
end
include_string(
    @__MODULE__,
    match(
        r"(?s)function same\(.*?\nend",
        read("benchmark/measurements/raycon_feedback_2026_12_28/transport/partial/dual.jl", String),
    ).match,
)
@testset "One-step RF histories, two policies and both restore forms" for mode in
                                                                          (ions, one_of, joint),
    policy in (:midpoint, :resolved)

    trial(mode, policy)
end
end
