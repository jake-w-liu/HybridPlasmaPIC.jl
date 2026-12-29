# Run in the candidate root with package + dependencies on Julia 1.13.
module A271FirstWork
using HybridPlasmaPIC, Serialization, Test
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
include(joinpath(pwd(), "test/models/support/heated_annulus.jl"))
include(joinpath(pwd(), "test/models/support/saved_states.jl"))
text = replace(read("test/models/toroidal_annulus_ion_rf.jl", String), "\r\n" => "\n")
include_string(@__MODULE__, match(r"(?s)const STEP, SITE.*?(?=@testset)", text).match)
include_string(
    @__MODULE__,
    match(r"(?s)function first_kick\(.*?(?=    function split_dose)", text).match,
)
function same(a, b)
    isequal(a, b) && return true
    typeof(a) === typeof(b) || return false
    if a isa AbstractArray
        return axes(a) == axes(b) && all(i -> same(a[i], b[i]), eachindex(a, b))
    end
    a isa Union{Number,Symbol,Type,AbstractString} && return false
    return nfields(a) > 0 && all(i -> same(getfield(a, i), getfield(b, i)), 1:nfields(a))
end
function shifted(saved, dx)
    changed = put(x -> x + dx, :ion_rf_phase, :opening_work, :stored)(saved)
    return put(x -> x - dx, :rk_defect)(changed)
end
function run()
    model = first_kick()
    step!(model..., STEP)
    before = H._checkpoint_state(model...)
    K = before.last_report.before[1]
    W = before.ion_rf_phase.opening_work
    @test before.step == 2 && W.ideal == RATE * Q(STEP)
    @show Float64(K) Float64(W.ideal) Float64(W.stored)
    small = Q(5 // 2^27)
    gross = 5 * (1 + floor(BigInt, K))
    bad = (
        "stored work exceeds" => shifted(before, gross),
        "first work exceeds" => shifted(before, small),
        "first momentum exceeds" =>
            put(x -> x + small, :ion_rf_phase, :opening_work, :momentum, 1)(before),
    )
    fixed = isdefined(H, :_tah_ion_rf_first_work)
    mktempdir() do dir
        file, arc = joinpath(dir, "state"), joinpath(dir, "archive")
        save_checkpoint(file, model...)
        archive_run(arc, model...; rng_seed = 1)
        meta = H.load_run(arc).meta
        step!(model..., STEP)
        expected = H._checkpoint_state(model...)
        for (read, path) in ((load_checkpoint!, file), (load_archive!, arc))
            restored = first_kick()
            read(restored..., path)
            @test same(H._checkpoint_state(restored...), before)
            step!(restored..., STEP)
            @test same(H._checkpoint_state(restored...), expected)
        end
        for (message, changed) in bad
            serialize(file, changed)
            H.save_run(arc, changed, meta)
            for (read, path) in ((load_checkpoint!, file), (load_archive!, arc))
                restored = first_kick()
                opened = H._checkpoint_state(restored...)
                if fixed
                    @test_throws message read(restored..., path)
                    @test same(H._checkpoint_state(restored...), opened)
                else
                    read(restored..., path)
                    @test same(H._checkpoint_state(restored...), changed)
                end
                @show message read fixed
            end
        end
    end
end
@testset "First stored work is limited by the next opening" run()
end
