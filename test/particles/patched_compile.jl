# The measurements in a fresh process for each state of the source, on one processor.
include("support/patched_copy.jl")
const STEPS = ([], ["1"], ["1", "2"], ["1", "2", "3", "4", "bounds", "dead"])
for parts in STEPS
    println("[patches] ", isempty(parts) ? "none" : join(parts, ' '))
    run_patched([map(k -> "particles_$k.patch", parts)...], ["particles/tier_decisions"])
end
