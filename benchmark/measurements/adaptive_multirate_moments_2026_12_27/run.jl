# Replay the complete static and wave programs. The original split and
# the parent-average oracle run on the same spatial discretization.
module ParentMoments
import HybridPlasmaPIC
using SHA

const mode_name = only(ARGS)
const HPM = HybridPlasmaPIC.AdaptiveMaxwellMultirate
const metric = :slab_moments

AdaptiveMaxwellVacuum(t) = HybridPlasmaPIC.AdaptiveMaxwellVacuum(t; metric)
AdaptiveMaxwellMultirate(t; dt) = HPM(t; dt, metric)

function operators(m::HPM)
    model = HPM(m._field.topology; dt = m.dt, metric, split = :parent_moments)
    oracle = invoke(operators, Tuple{Any}, m)
    steps = Int((mode_name == "static" ? 1 / 32 : 1 / 16) / m.dt)
    return (; model, oracle, steps)
end

function split_step(m::HPM, e, b, plan::NamedTuple; check = false)
    (; model, oracle, steps) = plan
    f = model._field
    if f.step == 0 || f.step == steps * model._substeps
        HybridPlasmaPIC.init!(model, e, b)
    end
    @assert f.electric == e && f.magnetic == b
    HybridPlasmaPIC.step_maxwell!(model)
    work = model._latest.work
    if check
        control = split_step(m, e, b, oracle; check = true)
        @assert control.electric == f.electric && control.magnetic == f.magnetic
        @assert control.work == work
    end
    return (; electric = copy(f.electric), magnetic = copy(f.magnetic), work)
end

println((; metric, wrapper = bytes2hex(sha256(replace(read(@__FILE__, String), "\r\n" => "\n")))))
include(joinpath(@__DIR__, "..", "adaptive_gauss_wave_2026_12_27", "run.jl"))
end
