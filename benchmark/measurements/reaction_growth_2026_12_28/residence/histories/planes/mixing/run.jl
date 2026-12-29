@assert length(ARGS) == 2 && last(ARGS) in ("before", "fixed")
last(ARGS) == "before" && mkdir(first(ARGS))
module Flat
include("uniform.jl")
end
module Plane
include("regions.jl")
end
if last(ARGS) == "fixed"
    for k in (:impact, :elastic, :recycle, :exhaust, :cells, :cellwarm)
        Flat.check(k)
        GC.gc()
    end
end
@show Sys.maxrss()
