# Temporary: all tests of the open Hall models in one process of the patched package.
include("support/open_hall_types.jl")
const MODELS = ("pressure", "checkpoint", "hybrid", "centered", "donor", "current")
check_patched(["boundaries/open_"; ["models/open_hall_$name" for name in MODELS]])
