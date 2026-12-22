# Temporary: the static analysis of the patched package.
include("support/open_hall_types.jl")
check_patched(["test_jet.jl", "test_quality.jl"])
