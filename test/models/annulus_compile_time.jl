# Temporary: the coupled tests of the toroidal annulus and the time of its steps, in the package
# as it is and in two patched copies.
using HybridPlasmaPIC, Test

const SOURCE, ACTIVE = pkgdir(HybridPlasmaPIC), dirname(Base.active_project())

function patched(patch)
    copy, environment = joinpath(mktempdir(), "HybridPlasmaPIC.jl"), mktempdir()
    cp(SOURCE, copy)
    run(`git -C $copy apply --stat --apply $(joinpath(@__DIR__, "support", patch))`)
    for name in filter(endswith(".toml"), readdir(ACTIVE))
        text = read(joinpath(ACTIVE, name), String)
        write(joinpath(environment, name), replace(text, SOURCE => copy))
    end
    return copy, environment
end

function julia(environment, arguments)
    command = `$(Base.julia_cmd()) --project=$environment $arguments`
    return success(run(ignorestatus(addenv(command, "JULIA_LOAD_PATH" => "@:@stdlib"))))
end

const STEPS = raw"""
using HybridPlasmaPIC
println(pkgdir(HybridPlasmaPIC))
mesh = ToroidalAnnulusGrid((5, 5, 5); R0 = 3.0, r_inner = 0.5, r_outer = 1.0)
bath = (number_density = 0.5, heat_capacity = 4.0, initial_temperature = 0.5)
for (name, reservoirs) in (("numbers", (0.25, 0.25)), ("bath", (bath, fill(0.25, 5, 5))))
    ions = [ParticleSet{3,Float64}(100)]
    load_toroidal_annulus_cold!(ions[1], mesh; number_density = 1)
    foreach(v -> v .= cos.(1:100) ./ 16, ions[1].v)
    options = (; pe0 = 0.25, pressure_reservoir = reservoirs, particle_boundary = :specular)
    st = init!(ToroidalAnnulusHybridPIC(mesh, ions; options...), ions)
    step!(st, ions, 1 / 64)
    seconds = [@elapsed step!(st, ions, 1 / 64) for _ = 1:9]
    println("STEP ", name, " ", round.(1000 .* sort(seconds); digits = 1), " ms")
    save_checkpoint(joinpath(ARGS[1], name), st, ions)
end
"""

const STATES = mktempdir()
const VARIANTS = (
    before = (SOURCE, ACTIVE),
    types = patched("annulus_types.patch"),
    phase = patched("annulus_phase.patch"),
)
for (name, (root, environment)) in pairs(VARIANTS)
    trace, states = tempname(), mkpath(joinpath(STATES, string(name)))
    println("VARIANT $name")
    @test julia(environment, ["-e", STEPS, states])
    tests = [joinpath(root, "test", "runtests.jl"), "models/toroidal_annulus_hybrid"]
    @test julia(environment, ["--trace-compile=$trace", "--trace-compile-timing", tests...])
    foreach(println, eachline(trace))
end
for file in ("numbers", "bath")
    @test allequal(read(joinpath(STATES, string(name), file)) for name in keys(VARIANTS))
end
