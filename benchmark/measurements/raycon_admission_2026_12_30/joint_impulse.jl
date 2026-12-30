# Run from the project root in the same environment as the repository.
# julia --project=. --threads=1,0 --check-bounds=yes -O1 PATH/joint_impulse.jl prior
# julia --project=. --threads=1,0 --check-bounds=yes -O1 PATH/joint_impulse.jl fixed
module RFJointImpulse
using LinearAlgebra, FFTW
include(
    abspath(
        "benchmark",
        "measurements",
        "raycon_feedback_2026_12_28",
        "transport",
        "partial",
        "dose",
        "inventory",
        "setup.jl",
    ),
)
include(abspath("test", "models", "support", "saved_states.jl"))
@assert VERSION >= v"1.13" && Threads.nthreads() == BLAS.get_num_threads() == 1
@assert realpath(pathof(H)) == realpath("src/HybridPlasmaPIC.jl")
FFTW.set_num_threads(1)
@assert length(ARGS) == 1 && only(ARGS) in ("prior", "fixed")
const FIXED = only(ARGS) == "fixed"

function same(@nospecialize(a), @nospecialize(b))
    a === b && return true
    typeof(a) === typeof(b) || return false
    if a isa AbstractArray
        return axes(a) == axes(b) && all(i -> same(a[i], b[i]), eachindex(a, b))
    elseif isbitstype(typeof(a)) || a isa Union{Number,Symbol,Type,AbstractString}
        return isequal(a, b)
    end
    return all(i -> same(getfield(a, i), getfield(b, i)), 1:nfields(a))
end

function check(T)
    case = setup(HALVES...; T)
    power = T(512)
    h = T(STEP)
    heat = joint(case; ion_power = power, launch_energy = T(1.5) * h * power)
    pe = T(Q(case.base.T[1]) / heat.ray.temperature)
    fresh() =
        first(plasma(case, [beams(case, 1, 1, 1 / 2, pe) for _ = 1:2], pe; ion_rf_heating = heat))
    st = fresh()
    for _ = 1:2
        step!(st, st.owners, h)
    end
    saved = H._checkpoint_state(st)
    K = saved.last_report.before[1]
    masses = [Q(p.m) * sum(Q, p.weight) for p in saved.species]
    @test saved.step == 2 && masses[1] == masses[2] > 0
    prior = [r.opening_work for r in saved.ion_rf_phase.receivers]
    @test all(w -> w.ideal > 0, prior)
    u = Q(eps(T)) / 2
    bound = 2u^2 * K + 3sum(masses) * Q(floatmin(T))^2
    @test sum(sum(abs2, w.momentum) / m for (w, m) in zip(prior, masses)) <= bound
    # A multiple of the first represented marker mass times an ordinary
    # machine velocity keeps the required even grid parity in both formats.
    multiplier = Q(saved.species[1].m) * Q(saved.species[1].weight[1])
    dp = multiplier * Q(T(1.25sqrt(Float64(masses[1] * bound)) / Float64(multiplier)))
    @test dp^2 > masses[1] * bound
    @test dp^2 <= sum(masses) * bound
    @test dp^2 < 2prior[1].ideal * masses[1]
    @show T Float64(K) Float64(dp) Float64(dp^2 / (masses[1] * bound))
    # Alter only the first release's momentum, never its thermal work, the
    # pending inventory, the total energy ledger, the trace or the latest kick.
    bad = saved
    for i = 1:2
        value = (i == 1 ? dp : Q(0), Q(0), Q(0))
        bad = put(value, :ion_rf_phase, :receivers, i, :opening_work, :momentum)(bad)
        H._tah_ion_rf_opening_work(st.owners[i], bad.ion_rf_phase.receivers[i].opening_work, 1)
    end
    mktempdir(@__DIR__) do dir
        raw, arc = joinpath(dir, "state.raw"), joinpath(dir, "state.arc")
        save_checkpoint(raw, st)
        archive_run(arc, st)
        meta = H.load_run(arc).meta
        step!(st, st.owners, h)
        expected = H._checkpoint_state(st)
        for (restore, path) in ((load_checkpoint!, raw), (load_archive!, arc))
            copy = fresh()
            restore(copy, path)
            @test same(H._checkpoint_state(copy), saved)
            step!(copy, copy.owners, h)
            @test same(H._checkpoint_state(copy), expected)
        end
        serialize(raw, bad)
        H.save_run(arc, bad, meta)
        for (restore, path) in ((load_checkpoint!, raw), (load_archive!, arc))
            dest = fresh()
            opening = H._checkpoint_state(dest)
            if FIXED
                @test_throws "first momentum exceeds" restore(dest, path)
                @test same(H._checkpoint_state(dest), opening)
            else
                restore(dest, path)
                @test same(H._checkpoint_state(dest), bad)
                @test iszero(toroidal_annulus_diagnostics(dest).accounting_defect)
            end
            @show T restore FIXED
        end
    end
end
@testset "Each receiver owns its first rounding impulse" begin
    for T in (Float64, Float32)
        check(T)
    end
end
end
