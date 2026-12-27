# Run in the parent project. The reader takes the same directory.
include("witness.jl")
check(:write, mkpath(only(ARGS)))
