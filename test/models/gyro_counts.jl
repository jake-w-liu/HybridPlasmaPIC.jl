# Temporary: how many pairs each case of slab_gyrokinetic_em.jl accepts and refuses.
include("support/slab_gyrokinetic_em.jl")

const AT_REST = (FIELDS, 2.0^-70)
const IN_FLIGHT = ((; permittivity = 2.0^80, permeability = 2.0^-80), 1.0)

function counts(st)
    r = st.pair.report[]
    r = hasproperty(r, :total) ? r.total : r
    parts = [getfield(r, i) for i = 1:nfields(r)]
    whole = [n for part in parts if !(part isa Rational) for n in part]
    return Tuple(whole[(end-2):end]), Float64.(filter(part -> part isa Rational, parts)[1:2])
end

@testset "Counts" begin
    for (name, options) in (
        "weighted rings" => (; FIXED..., WEIGHTED...),
        "coupled rings" => (; COUPLED..., WEIGHTED...),
        "coupled rings, equal weights" => COUPLED,
        "coupled rings across populations" => (; COUPLED..., CROSS...),
        "channels of coupled rings" => (; COUPLED..., CHANNEL...),
    )
        for (place, (fields, dt)) in ("rest" => AT_REST, "flight" => IN_FLIGHT), seed = 1:6
            st, species = model((; options..., fields..., collision_rng = Xoshiro(seed)))
            rows = map(1:6) do _
                step!(st, species, dt)
                return counts(st)
            end
            println("[count] $name | $place | seed $seed | ", join(first.(rows), " "))
            println("[work]  $name | $place | seed $seed | ", join(last.(last.(rows)), " "))
        end
        @test true
    end
end
