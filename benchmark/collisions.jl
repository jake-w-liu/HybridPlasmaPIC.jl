# P02/M013 serial collision call timing and allocation. The separate peak
# driver uses the same workloads in fresh processes. See docs/LOCAL_COULOMB.md.
#
#   julia --project=. benchmark/collisions.jl

# The revision comparator includes this fixture under each source module.
if !isdefined(@__MODULE__, :HybridPlasmaPIC)
    import HybridPlasmaPIC
end

module CollisionResourceObservation
using ..HybridPlasmaPIC
using Printf, Random, Statistics

const HOMOGENEOUS = ("Coulomb", "BGK", "MCC")
const LOCAL = (
    "local-single",
    "local-mixed",
    "local-balanced",
    "local-clustered",
    "local-extreme",
    "local-production",
)
const SIZES = (101, 1001, 10001)
const REPEATS = 5

function homogeneous(::Type{T}, label, N, reuse) where {T}
    ps = ParticleSet{3,T}(N; q = one(T), m = one(T))
    initial = Xoshiro(7)
    for p = 1:N, c = 1:3
        ps.x[c][p] = zero(T)
        ps.v[c][p] = T(randn(initial))
    end
    rng = Xoshiro(12)
    scratch = if reuse
        work = map(similar, ps.v)
        if label == "Coulomb"
            (; work, index_work = zeros(Int, N))
        elseif label == "BGK"
            (; work, selection_work = falses(N))
        else
            (; work)
        end
    else
        (;)
    end
    step = if label == "Coulomb"
        () -> collide_coulomb!(ps, T(0.8), T(0.05); rng, scratch...)
    elseif label == "BGK"
        () -> collide_bgk!(ps, T(0.5), T(0.1); rng, scratch...)
    elseif label == "MCC"
        bath = (; nσ = one(T), T_n = T(0.2), m_n = one(T))
        () -> collide_neutral_mcc!(ps, T(0.01); bath..., rng, scratch...)
    else
        error("Unknown homogeneous profile $label")
    end
    return (; step, species = (ps,), rng)
end

function local_population(g::FourierGrid{D,T}, cells, markers, s, light, seed) where {D,T}
    # The fourth population is a neutral spectator in the mixed case.
    charge = s == 4 ? 0 : s
    ps = ParticleSet{D,T}(length(cells) * markers; q = T(charge), m = T(s^2))
    rng = Xoshiro(seed)
    for (cell, I) in enumerate(cells), slot = 1:markers
        index = (cell - 1) * markers + slot
        # Unit grid spacing, with every marker away from the periodic seam.
        fraction = T(1 / 4) + T(slot) / T(2 * (markers + 1))
        for d = 1:D
            ps.x[d][index] = T(I[d] - 1) + fraction
        end
        for c = 1:3
            ps.v[c][index] = T(randn(rng))
        end
        ps.weight[index] = isodd(slot) ? one(T) : light
    end
    return ps
end

# Grid dimensions and positive marker counts per occupied cell.
function layout(label)
    label == "local-single" && return (1024,), (8,)
    label == "local-mixed" && return (32, 32), (8, 4, 1, 2)
    label == "local-balanced" && return (16, 16, 16), (13, 5)
    label == "local-clustered" && return (16, 16, 16), (97, 31)
    label == "local-extreme" && return (16, 16, 16), (65537, 3)
    label == "local-production" && return (32, 32, 32), (25, 7)
    error("Unknown local collision profile $label")
end

function workload(::Type{T}, label, reuse, N = last(SIZES)) where {T}
    label in HOMOGENEOUS && return homogeneous(T, label, N, reuse)
    n, counts = layout(label)
    return local_workload(FourierGrid(n, T.(n)), label, counts, reuse)
end

function local_workload(g::FourierGrid{D,T}, label, counts, reuse) where {D,T}
    cells = if label == "local-clustered"
        filter(I -> I[1] <= 2, CartesianIndices(g.n))
    elseif label == "local-extreme"
        [first(CartesianIndices(g.n))]
    else
        CartesianIndices(g.n)
    end
    light = label == "local-single" ? one(T) : label == "local-mixed" ? T(2.0^-32) : T(1 / 8)
    # Preserve the original velocity streams for the two existing 3D profiles.
    original = label in ("local-balanced", "local-clustered")
    species = [
        local_population(g, cells, count, s, light, original ? 7 : 6 + s) for
        (s, count) in enumerate(counts)
    ]
    rng = Xoshiro(12)
    scratch = reuse ? (; workspace = CoulombCollisionWorkspace(species, g)) : (;)
    opts = (; coulomb_log = T(3), epsilon0 = one(T), weight_to_number = one(T))
    step = () -> collide_coulomb!(species, g, T(1 / 1024); opts..., rng, scratch...)
    return (; step, species, rng)
end

# The closure types are concrete here. Only the public call is measured.
function measure(label, T, scratch, default)
    N = sum(nparticles, scratch.species)
    reused = Vector{Float64}(undef, REPEATS)
    fresh = similar(reused)
    scratch.step()
    default.step()
    GC.gc()
    for i in eachindex(reused)
        # Keep each pair at the same trajectory step and alternate which runs first.
        if isodd(i)
            reused[i] = @elapsed scratch.step()
            fresh[i] = @elapsed default.step()
        else
            fresh[i] = @elapsed default.step()
            reused[i] = @elapsed scratch.step()
        end
    end
    scratch_bytes = @allocated scratch.step()
    default_bytes = @allocated default.step()
    @assert length(scratch.species) == length(default.species)
    for (a, b) in zip(scratch.species, default.species)
        @assert all(isfinite, Iterators.flatten(a.v))
        @assert isequal(a.v, b.v)
    end
    @assert scratch.rng == default.rng
    @assert rand(scratch.rng, UInt64) == rand(default.rng, UInt64)
    @assert all(>(0), reused) && all(>(0), fresh)
    @printf(
        "%-16s %-7s N=%7d  scratch %7.1f ns/p (%4d B) | default %7.1f ns/p (%8d B, %5.1f B/p)\n",
        label,
        string(T),
        N,
        1e9 * minimum(reused) / N,
        scratch_bytes,
        1e9 * minimum(fresh) / N,
        default_bytes,
        default_bytes / N,
    )
    println((
        profile = label,
        precision = T,
        particles = N,
        scratch_seconds = reused,
        default_seconds = fresh,
        scratch_median = median(reused),
        default_median = median(fresh),
        paired_median = median(reused ./ fresh),
        ratio_of_medians = median(reused) / median(fresh),
    ))
    return nothing
end

function campaign()
    println("HybridPlasmaPIC complete collision call (warmed minimum, median and allocation)")
    println((julia = VERSION, arch = Sys.ARCH, cpu = Sys.CPU_NAME, threads = Threads.nthreads()))
    for T in (Float32, Float64), N in SIZES, label in HOMOGENEOUS
        measure(label, T, workload(T, label, true, N), workload(T, label, false, N))
    end
    for T in (Float32, Float64), label in LOCAL
        measure(label, T, workload(T, label, true), workload(T, label, false))
    end
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    CollisionResourceObservation.campaign()
end
