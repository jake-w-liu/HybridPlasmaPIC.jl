ENV["HPIC_TEST_PROCESSES"] = "1"
include(joinpath(pwd(), "test", "runtests.jl"))
