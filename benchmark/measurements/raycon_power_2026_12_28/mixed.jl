# Frozen pre-run contract for the deuterium / helium control, 2a56e9cc.
# Require all 2/4/8/16-step runs at end time 1/256 to close each launch and
# stored work and keep the charge defect under 1e-12 of the charge.
# Per-species total absorption and velocity arrays must converge between
# orders 0.7 and 1.3 (endpoint slope of the three successive differences).
# The mesh and ray tolerance stay fixed. A missed check stays recorded.
using HybridPlasmaPIC, Test, Serialization, LinearAlgebra
include_string(
    @__MODULE__,
    first(split(read(joinpath(@__DIR__, "historical.jl"), String), "run(ARGS...)")),
)
function mixed(n)
    case = setup((2.0, 1.0, 0.5), (4.0, 2.0, 0.25))
    pair = (2 => 2, 3 => 1)
    inputs = (;
        feedback = (; SURFACE..., ion_populations = pair),
        ion_power = 512.0,
        deposition_scale = exp(32) / 2,
        deposition = :resolved,
        lnE20 = -32.0,
        rtol = 1e-9,
        atol = 1e-10,
    )
    ray = raycon_annulus_ion_heating(
        case.mesh,
        case.units,
        case.prob,
        pair;
        case.launch...,
        inputs...,
    )
    unit = Float64(Q(case.base.T[1]) / ions(setup(DEUTERIUM)).ray.temperature)
    pe = 7 / 8 * 5 / 4 * unit
    species = [beams(case, 2, 2, 1 / 8, 3 / 4 * unit), beams(case, 1, 1, 5 / 8, 3 / 2 * unit)]
    run = plasma(case, species, pe; ion_rf_heating = ray)
    for i = 1:n
        step!(run..., 1 / 256 / n)
        diag = toroidal_annulus_diagnostics(run...)
        @test iszero(diag.accounting_defect)
        @test abs(diag.deposited_charge_defect) <= 1e-12 * sum(diag.charge)
        f = diag.ion_rf_heating
        @test f.cumulative_debit == 2 * i / n
        total = f.cumulative_other_species_absorption + f.cumulative_unallocated_launch
        for recv in f.receivers
            @test recv.cumulative_absorption.mapped ==
                  recv.cumulative_work.ideal + recv.total_pending
            total += sum(recv.cumulative_absorption)
        end
        @test total == f.cumulative_debit
    end
    result = toroidal_annulus_diagnostics(run...).ion_rf_heating
    doses = map(x -> Float64(sum(x.cumulative_absorption)), result.receivers)
    transfer = map(x -> Float64(x.cumulative_work.stored), result.receivers)
    waiting = map(x -> Float64(x.total_pending), result.receivers)
    println((; n, doses, transfer, waiting))
    flush(stdout)
    return (;
        dose1 = doses[1],
        dose2 = doses[2],
        v1 = vcat(species[2].v...),
        v2 = vcat(species[1].v...),
    )
end
@show VERSION Threads.nthreads() BLAS.get_num_threads() pathof(H)
@testset "Mixed receiver refinement" begin
    runs = map(n -> timed(n, () -> mixed(n)), (2, 4, 8, 16))
    for field in keys(first(runs))
        values = map(r -> getproperty(r, field), runs)
        differences = ntuple(i -> norm(values[i+1] - values[i]), 3)
        order = log2(first(differences) / last(differences)) / 2
        @show field differences order
        @test differences[1] > differences[2] > differences[3] > 0
        @test 0.7 <= order <= 1.3
    end
end
