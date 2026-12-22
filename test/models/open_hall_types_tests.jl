# Temporary: the tests of all open Hall models in one process of the patched package.
include("support/open_hall_types.jl")
check_patched(["models/open_hall_$name" for name in ("hybrid", "centered", "donor", "current")])
