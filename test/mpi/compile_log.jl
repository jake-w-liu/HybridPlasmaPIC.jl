# Temporary: print what rank 0 compiles for this file, with the time of each method.
ENV["PMI_RANK"] == "0" && ccall(:jl_force_trace_compile_timing_enable, Cvoid, ())
module Hybrid
include("pencil_hybrid.jl")
end
