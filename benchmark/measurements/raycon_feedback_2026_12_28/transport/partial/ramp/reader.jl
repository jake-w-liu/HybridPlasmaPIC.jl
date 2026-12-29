using HybridPlasmaPIC, Serialization, LinearAlgebra, FFTW, Test
@assert VERSION == v"1.13.5" &&
        Threads.nthreads() == BLAS.get_num_threads() == 1 &&
        !haskey(ENV, "PMI_RANK")
@assert startswith(pathof(HybridPlasmaPIC), pwd())
FFTW.set_num_threads(1)
push!(ARGS, "read")
include(
    joinpath(
        pwd(),
        "benchmark",
        "measurements",
        "raycon_feedback_2026_12_28",
        "transport",
        "partial",
        "dual.jl",
    ),
)
flush(stdout)
# Histories written with the earlier A197 policy. Both old and current
# opening maps must remain bitwise readable. Different integrators can
# produce different future plasma. Measure that separately.
@testset "A197 old histories, both readers" begin
    for cfg in POLICY
        T, full, _ = cfg
        prefix = joinpath(ENV["RAYCON_PRIOR"], "a190-" * string(T))
        expected = deserialize(prefix * ".raw")
        former = deserialize(prefix * ".final")
        reached = map(((load_checkpoint!, ".raw"), (load_archive!, ".arc"))) do (reader, suffix)
            st = simulation(cfg...)
            reader(st, prefix * suffix)
            @test same(H._checkpoint_state(st), expected)
            for j = 3:length(DURATIONS)
                before = physical(st)
                step!(st, st.owners, HSTEP * DURATIONS[j])
                check_dose(st, j, before, full)
            end
            current = H._checkpoint_state(st)
            dpe = maximum(abs, current.fields.pe - former.fields.pe)
            dv = maximum(
                maximum(abs, current.species[i].v[c] - former.species[i].v[c]) for i = 1:2, c = 1:3
            )
            println((; T, reader, old_equal = same(current, former), dpe, dv))
            current
        end
        @test same(reached...)
        @test all(run -> same(run, former), reached)
    end
end
flush(stdout)
# Run the original step body from the immutable snapshot as a second method.
# The two variants share field operators. Check all marker velocities and
# pressures against the separately run original/candidate trajectories.
const oldfile = joinpath(ENV["RAYCON_CONTROL"], "src", "models", "toroidal_annulus_hybrid_pic.jl")
const marker = "function step!(st::ToroidalAnnulusHybridPIC"
const priorbody =
    "function _a201_old!(st::ToroidalAnnulusHybridPIC" * last(split(read(oldfile, String), marker))
include_string(H, priorbody, oldfile)
const prior_vectors = deserialize(joinpath(OUT, "baseline-full.bin"))
const current_vectors = deserialize(joinpath(OUT, "corrected-full.bin"))
function sample_cost(old, k)
    n = 2^k
    st = simulation(Float64, true, :resolved; launch_e = 8192, launch_i = 512)
    stepper = old ? H._a201_old! : step!
    sample = @timed for j = 1:n
        stepper(st, st.owners, 2HSTEP / n)
    end
    d = toroidal_annulus_diagnostics(st)
    @test iszero(d.accounting_defect)
    reference = (old ? prior_vectors : current_vectors)[k]
    @test st.fields.pe == reference.pressure
    @test vcat(st.owners[1].v...) == reference.dvel
    @test vcat(st.owners[2].v...) == reference.hevel
    println((; old, n, sample.time, sample.bytes, sample.gctime, rss = Sys.maxrss()))
    flush(stdout)
    return (sample.time, sample.bytes)
end
@testset "Shared rounding including both extreme binades" begin
    for T in (Float32, Float64)
        for x in (
            nextfloat(zero(T)),
            floatmin(T),
            prevfloat(one(T)),
            one(T),
            nextfloat(one(T)),
            prevfloat(floatmax(T)),
            floatmax(T),
        )
            lower = (Q(prevfloat(x)) + Q(x)) / 2
            upper = Q(x) + Q(eps(x)) / 2
            for w in (Q(1 // 7), Q(1 // 2), Q(1))
                average = w * Q(x) + (1 - w) * Q(prevfloat(x))
                unit = Q(1) / average
                for total in
                    (w * lower + (1 - w) * Q(prevfloat(x)), w * upper + (1 - w) * Q(prevfloat(x)))
                    @test H._tah_rf_density_matches(T, 1.0, total, unit)
                    x >= floatmin(T) && @test !H._tah_rf_density_matches(T, 1.25, total, unit)
                    for t in
                        (nextfloat(0.0), floatmin(Float64), 1.0, prevfloat(1.0), floatmax(Float64))
                        p = Q(t) + Q(eps(t)) / 4
                        @test H._tah_rf_density_matches(T, 1.0, total, unit, (t, p))
                        @test H._tah_rf_density_matches(T, t, total, unit * Q(t), (1.0, Q(t)))
                    end
                end
            end
        end
        for x in (nextfloat(0.0), floatmin(Float64), 1.0, prevfloat(1.0), floatmax(Float64))
            for u in ((Q(prevfloat(x)) + Q(x)) / 2, Q(x) + Q(eps(x)) / 2)
                ok = iseven(reinterpret(UInt64, x))
                @test H._tah_rf_density_matches(T, x, Q(1), u, (x, u^2)) == ok
            end
        end
    end
end
# A species-wide momentum average differs from the full marker-vector observable.
for (payload, arrays) in ((:before, prior_vectors), (:after, current_vectors)),
    (field, pop) in ((:hevel, 2), (:dvel, 1))

    bulk = x -> begin
        w = Q.(x.start[pop].weight)
        v = reshape(getproperty(x, field), :, 3)
        return [dot(w, Q.(view(v, :, j))) / sum(w) for j = 1:3]
    end
    mean_velocities = map(bulk, arrays)
    z = ntuple(i -> norm(Float64.(mean_velocities[i+1] - mean_velocities[i])), 3)
    println((; payload, field, bulk_differences = z, bulk_order = log2(z[1] / z[3]) / 2))
end
include("faults.jl")
@testset "Paired full live steps" begin
    for old in (true, false)
        sample_cost(old, 1)
    end
    data = Dict()
    for i = 1:3, old in (iseven(i) ? (false, true) : (true, false))
        GC.gc(true)
        data[(old, i)] = sample_cost(old, 3)
    end
    middle(v) = sort(v)[2]
    for (component, metric) in enumerate((:time, :bytes))
        a, b = map(old -> [data[(old, i)][component] for i = 1:3], (true, false))
        ratio = middle(b) / middle(a)
        paired = middle(b ./ a)
        println((; metric, a, b, ratio, paired))
        @test max(ratio, paired) <= 1.5
    end
end
println((; peak = Sys.maxrss()))
