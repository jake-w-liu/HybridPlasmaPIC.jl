# Temporary: the time that walls cost, in the package as it is and with the proposed change.
include("support/annulus_patched.jl")

const WALLS = raw"""
using HybridPlasmaPIC, Profile, Serialization
const Q = Rational{BigInt}
println(pkgdir(HybridPlasmaPIC))
torus = (; R0 = 3.0, r_inner = 0.5, r_outer = 1.0)
bent = (; elongation = 1.5, vertical_shift = 0.25)
full = (; bent..., radial_shift = -0.125, triangularity = 0.25)
shapes = ((;), (; elongation = 1.5), bent, (; elongation = 1.5, radial_shift = -0.125), full)
views = []
for T in (Float32, Float64), (number, shape) in enumerate(shapes)
    mesh = ToroidalAnnulusGrid((5, 5, 5); T, map(T, torus)..., map(T, shape)...)
    width = mesh.L[1]
    tiny = [eps(T), eps(T)^2, floatmin(T), nextfloat(zero(T)), prevfloat(width)]
    offsets = [T.(width .* (1:40) ./ 41); tiny]
    points = [(xi, T(mod(0.37i, 1)), T(mod(0.61i, 1))) for (i, xi) in enumerate(offsets)]
    phases = [toroidal_annulus_material_phase(mesh, p; coordinates = :logical) for p in points]
    exact = all(phases[i].logical[1] == offsets[i] for i in eachindex(offsets))
    # The same points moved by a displacement that no float represents.
    moved = [p.position .+ (Q(1) // 3^30, Q(0), Q(1) // 7^20) for p in phases[1:40]]
    again = [toroidal_annulus_material_phase(mesh, p) for p in moved]
    seconds = @elapsed foreach(p -> toroidal_annulus_material_phase(mesh, p), moved)
    println("PHASE ", T, " shape ", number, " ", exact, " ", round(1e6 * seconds / 40), " us")
    push!(views, string.([p.logical for p in phases]), string.([p.logical for p in again]))
    # Flights that end inside, touch a wall or leave the annulus.
    contacts = map(1:120) do i
        point = map(T, phases[mod1(i, 40)].position)
        velocity = T.((cos(i), sin(2i), cos(3i)))
        string(toroidal_annulus_contact(mesh, point, velocity, T(2)^(mod1(i, 9) - 7)))
    end
    println("CONTACTS ", count(!=("nothing"), contacts), " of ", length(contacts))
    push!(views, contacts)
end
serialize(ARGS[1] * ".views", views)

laws = (inner = :specular, outer = (law = :thermal, temperature = 0.5, seed = 1))
function work(m, file)
    mesh = ToroidalAnnulusGrid((5, 5, 5); torus..., full...)
    count = 100 * m^3
    ions = [ParticleSet{3,Float64}(count)]
    load_toroidal_annulus_cold!(ions[1], mesh; number_density = 1, particles_per_cell = (m, m, m))
    foreach(v -> v .= cos.(1:count) ./ 16, ions[1].v)
    options = (; pe0 = 0.25, particle_boundary = :mixed, wall_laws = laws)
    st = ToroidalAnnulusHybridPIC(mesh, ions; options...)
    say(text, t) = println("MARKERS ", count, " ", text, " ", round(t; digits = 2), " s")
    say("started", @elapsed(init!(st, ions)))
    say("stepped", @elapsed(step!(st, ions, 1 / 64)))
    say("saved", @elapsed(save_checkpoint(file, st, ions)))
end
work(1, tempname())
work(2, tempname())
work(3, ARGS[1])
Profile.init(; n = 10^7, delay = 0.005)
@profile work(3, tempname())
if ARGS[2] == "many"
    work(5, tempname())
end
wide = IOContext(stdout, :displaysize => (10^6, 240))
Profile.print(wide; format = :flat, sortedby = :count, mincount = 40)
"""

const STATES = mktempdir()
const VARIANTS = (before = (SOURCE, ACTIVE), speed = patched("annulus_speed.patch"))
for ((name, (_, environment)), size) in zip(pairs(VARIANTS), ("few", "many"))
    println("VARIANT $name")
    @test julia(environment, ["-e", WALLS, joinpath(STATES, string(name)), size])
end
for file in ("", ".views")
    @test allequal(read(joinpath(STATES, string(name, file))) for name in keys(VARIANTS))
end
