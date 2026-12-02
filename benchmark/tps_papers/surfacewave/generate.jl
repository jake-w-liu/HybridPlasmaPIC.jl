# End-to-end serial Julia production. Stages are also usable on their own;
# separate namespaces keep their CLI helpers out of the package's public API.
module Equilibrium
include("equilibrium.jl")
end
module Longitudinal
include("longitudinal.jl")
end
module Pulse
include("pulse.jl")
end
module Maxwell
include("maxwell.jl")
end
module Stability
include("stability.jl")
end
module Continuation
include("continuation.jl")
end
module Covariance
include("covariance.jl")
end
module Panels
include("panels.jl")
end

include("io.jl")
function generate(out)
    publish(out) do root
        for (name, run) in (
            ("equilibrium", Equilibrium.generate_equilibrium),
            ("longitudinal", Longitudinal.generate_longitudinal),
            ("pulse", Pulse.generate_pulse),
            ("maxwell", Maxwell.generate_maxwell),
            ("stability", Stability.generate_stability),
            ("continuation", Continuation.generate_continuation),
            ("covariance", Covariance.covariance),
        )
            println("generating $name")
            flush(stdout)
            run(joinpath(root, name))
        end
        Panels.panels(root, joinpath(root, "panels"))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    generate(only(ARGS))
end
