# Temporary: the run time of open Hall steps with and without the patch.
include("support/open_hall_types.jl")
const SOURCE, PATCHED, ENVIRONMENT = patched_copy()
const STATES, SCRIPT = mktempdir(), joinpath("benchmark", "open_hall_pic_step.jl")
const ACTIVE = dirname(Base.active_project())
const PACKAGES = (current = (SOURCE, ACTIVE), patched = (PATCHED, ENVIRONMENT))
for round = 1:2, (name, (root, project)) in pairs(PACKAGES)
    println(name)
    for nodes in ("33,16", "17,8,8")
        state = joinpath(STATES, "$name-$nodes-$round")
        @test run_in(project, [joinpath(root, SCRIPT), "--child", nodes, "Float64", state])
    end
    round == 1 && @test run_in(project, [joinpath(root, SCRIPT), "--pressure"])
end
for nodes in ("33,16", "17,8,8")
    states = [read(joinpath(STATES, "$name-$nodes-$round")) for name in keys(PACKAGES), round = 1:2]
    @test allequal(states)
end
