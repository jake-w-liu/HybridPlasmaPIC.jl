using Test, LinearAlgebra, FFTW, Serialization
FFTW.set_num_threads(1)
@assert VERSION == v"1.13.5" && Threads.nthreads() == BLAS.get_num_threads() == 1
@assert !haskey(ENV, "PMI_RANK")
const root = joinpath(
    pwd(),
    "benchmark",
    "measurements",
    "raycon_feedback_2026_12_28",
    "transport",
    "partial",
)
const payload = only(ARGS)
empty!(ARGS)
push!(ARGS, "probe")
include(joinpath(root, "dual.jl"))
const jsrc = read(joinpath(root, "joint.jl"), String)
include_string(@__MODULE__, first(split(jsrc, "@testset \"Additional")), joinpath(root, "joint.jl"))
const sizes = (2, 4, 8, 16)
function measured(n, e, i; keep = false)
    st = simulation(
        Float64,
        true,
        :resolved;
        electrons = e,
        ions = i,
        launch_e = 8192,
        launch_i = 512,
    )
    h = 2HSTEP / n
    density = copy(st.fields.n)
    start = deepcopy(st.owners)
    doses = Any[]
    trajectories = Any[]
    clock = @timed for j = 1:n
        step!(st, st.owners, h)
        d = toroidal_annulus_diagnostics(st)
        @test iszero(d.accounting_defect)
        if e
            f = d.rf_heating
            power = Float64.(f.gain_one_power_density)
            push!(doses, power)
        end
        if keep
            push!(
                trajectories,
                (
                    x = map(p -> deepcopy(p.x), st.owners),
                    v = map(p -> deepcopy(p.v), st.owners),
                    pe = copy(st.fields.pe),
                    n = copy(st.fields.n),
                    ion = i ?
                          map(r -> Float64(r.last_work.stored), d.ion_rf_heating.receivers) :
                          nothing,
                ),
            )
        end
    end
    d = toroidal_annulus_diagnostics(st)
    @test d.time == 2HSTEP && d.step == n
    println((; payload, n, e, i, time = clock.time, bytes = clock.bytes, peak = Sys.maxrss()))
    flush(stdout)
    he, dt =
        i ? map(r -> Float64(sum(r.cumulative_absorption)), d.ion_rf_heating.receivers) : (0.0, 0.0)
    electron =
        e ?
        Float64(d.rf_heating.cumulative_work + d.rf_heating.cumulative_outside_absorbed_energy) :
        0.0
    vel = vcat((p.v[c] for p in st.owners for c = 1:3)...)
    return (;
        he,
        dt,
        electron,
        hevel = vcat(st.owners[2].v...),
        dvel = vcat(st.owners[1].v...),
        vel,
        pressure = copy(st.fields.pe),
        density,
        start,
        doses,
        trajectories,
        gamma = st.closure.γ,
    )
end
@testset "A201 decomposed exact trajectories" begin
    for (e, i, group) in (
        (true, true, "full"),
        (true, false, "electron"),
        (false, true, "ion"),
        (false, false, "passive"),
    )
        result = map(n -> measured(n, e, i; keep = true), sizes)
        for name in (:he, :dt, :electron, :hevel, :dvel, :pressure)
            X = map(t -> getproperty(t, name), result)
            diff = ntuple(j -> norm(X[j+1] - X[j]), 3)
            rate = log2(first(diff) / last(diff)) / 2
            println((; payload, group, name, diff, rate))
        end
        serialize(joinpath(OUT, payload * "-" * group * ".bin"), result)
        flush(stdout)
    end
end
