# Complete warmed step from identical initial states. Construction, init!,
# diagnostic reduction, and the comparison between runs are outside the timer.
module IonizingElectrostaticResources
using HybridPlasmaPIC, Random

function fixture(::Type{T}, count, births) where {T}
    g = FourierGrid((64,), (one(T),))
    e = ParticleSet{1,T}(count; q = -1, m = 1)
    i = ParticleSet{1,T}(count; q = 1, m = 4)
    for p = 1:count
        e.x[1][p] = i.x[1][p] = T(p - 1) / T(count)
        e.id[p], i.id[p] = UInt64(p), UInt64(count + p)
    end
    e.weight .= i.weight .= one(T)
    fill!(e.v[1], T(1 / 4))
    for p = 1:births
        e.v[1][1+(p-1)*(count÷births)] = one(T)
    end
    species = [e, i]
    model = IonizingElectrostaticPIC(
        g,
        species;
        neutral_inventory = 4count,
        cross_section = 4096,
        E_iz = T(1 / 8),
        rng = Xoshiro(702),
    )
    init!(model, species)
    return model, species
end

function measure(::Type{T}, count, births; samples = 3) where {T}
    h = T(1 / 64)
    warm, particles = fixture(T, count, births)
    step!(warm, particles, h)
    seconds, bytes = Vector{Float64}(undef, samples), Vector{Int}(undef, samples)
    for sample = 1:samples
        model, species = fixture(T, count, births)
        observation = @timed step!(model, species, h)
        receipt = electrostatic_diagnostics(model, species).last_ionization
        receipt.events == births || error("unexpected number of births in the benchmark")
        seconds[sample], bytes[sample] = observation.time, observation.bytes
    end
    println((; T, count, births, seconds, bytes))
    return nothing
end

println((julia = VERSION, source = pathof(HybridPlasmaPIC), arch = Sys.ARCH, cpu = Sys.CPU_NAME))
for T in (Float32, Float64), count in (512, 8192), births in (0, 4)
    measure(T, count, births)
end
end
