# Temporary: annular models with many markers, each in a process of its own.
using HybridPlasmaPIC, Test

const CODE = raw"""
using HybridPlasmaPIC
m = parse(Int, ARGS[1])
mesh = ToroidalAnnulusGrid((5, 5, 5); R0 = 3.0, r_inner = 0.5, r_outer = 1.0)
ions = [ParticleSet{3,Float64}(100 * m^3)]
load_toroidal_annulus_cold!(ions[1], mesh; number_density = 1, particles_per_cell = (m, m, m))
say(text, t) = println("MARKERS ", 100 * m^3, " ", text, " ", round(t; digits = 1), " s")
work() = begin
    pressure = (; pe0 = 0.25, pressure_reservoir = (0.25, 0.25))
    seconds = @elapsed st = ToroidalAnnulusHybridPIC(mesh, ions; pressure...)
    say("built", seconds)
    say("started", @elapsed(init!(st, ions)))
    say("stepped", @elapsed(step!(st, ions, 1 / 64)))
    say("saved", @elapsed(save_checkpoint(tempname(), st, ions)))
end
ARGS[2] == "task" ? wait(Threads.@spawn(work())) : work()
"""
const ACTIVE = Base.active_project()
for place in ("task", "main"), m in (14, 17, 20, 25)
    command = `$(Base.julia_cmd()) --project=$ACTIVE -e $CODE $m $place`
    child = run(ignorestatus(addenv(command, "JULIA_LOAD_PATH" => "@:@stdlib")))
    result = "$(success(child)) $(child.exitcode) $(child.termsignal)"
    println("RESULT $(100 * m^3) markers in the $place: $result")
    flush(stdout)
end
