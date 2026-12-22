# Temporary: print what rank 0 compiles for these files, with the time of each method.
ENV["PMI_RANK"] == "0" && ccall(:jl_force_trace_compile_timing_enable, Cvoid, ())
module Checkpoint
include("pencil_checkpoint.jl")
end
module Maxwell
include("pencil_maxwell.jl")
end
