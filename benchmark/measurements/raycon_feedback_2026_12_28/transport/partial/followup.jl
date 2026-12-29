include("dual.jl")
const study = read(joinpath(@__DIR__, "joint.jl"), String)
include_string(Main, first(split(study, "@testset \"Additional")), joinpath(@__DIR__, "joint.jl"))

function control(n, electrons, ions)
    st = simulation(Float64, true, :resolved; electrons, ions, launch_e = 8192, launch_i = 512)
    for j = 1:n
        step!(st, st.owners, 2HSTEP / n)
    end
    d = toroidal_annulus_diagnostics(st)
    @test iszero(d.accounting_defect)
    @test hasproperty(d, :rf_heating) == electrons
    @test hasproperty(d, :ion_rf_heating) == ions
    @test d.time == 2HSTEP
    return (; hevel = vcat(st.owners[2].v...), dvel = vcat(st.owners[1].v...))
end
function decompose(n)
    f = refined_history(n)
    e = control(n, true, false)
    i = control(n, false, true)
    off = control(n, false, false)
    return (; f, e, i, off)
end
function reveal(cases, field)
    getv(x) = getproperty(x, field)
    full = map(x -> getv(x.f), cases)
    background = map(x -> getv(x.e), cases)
    difference = map(-, full, background)
    single = map(x -> getv(x.i) - getv(x.off), cases)
    deltas(X) = ntuple(j -> norm(X[j+1] - X[j]), length(X) - 1)
    order(y) = ntuple(j -> log2(y[j] / y[j+1]), length(y) - 1)
    residual = deltas(difference) ./ deltas(full)
    for (kind, vectors) in (
        (:full, full),
        (:electrons, background),
        (:combined_minus_electrons, difference),
        (:ions_minus_passive, single),
    )
        z = deltas(vectors)
        println((;
            field,
            kind,
            delta = z,
            pair_rates = order(z),
            initial_fit = log2(z[1] / z[3]) / 2,
            late_fit = log2(z[2] / z[4]) / 2,
        ))
    end
    println((; field, cross_fraction = residual))
end
@testset "A190 mechanism follow-up" begin
    trajectories = map(decompose, (2, 4, 8, 16, 32))
    reveal(trajectories, :hevel)
    reveal(trajectories, :dvel)
end
println((; peak = Sys.maxrss()))
