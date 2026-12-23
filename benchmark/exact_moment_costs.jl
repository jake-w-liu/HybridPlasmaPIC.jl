# P42: cost of exact particle moments and gathers before and after their integer sums.
#
#   julia --startup-file=no --threads=1 --project=. benchmark/exact_moment_costs.jl BASELINE
#
# BASELINE is a checkout of the parent of the change. Both revisions must return
# identical exact sums, rounded densities and model states. Every kernel case must
# also be faster than the baseline. The density rows give the cost of the exact
# fallback over the exponent range beside the ordinary call.
using FFTW, Profile, Random

const BASELINE_SHA = "4750c1043e062dda997bf7a4486f73058cf20228"
length(ARGS) == 1 || error("Expected the baseline checkout")
const BASELINE = realpath(only(ARGS))
const CURRENT = realpath(joinpath(@__DIR__, ".."))
# Packages that only older revisions load come from the environment that shared_environment.jl
# prepares in the baseline.
push!(LOAD_PATH, BASELINE)
BASELINE != CURRENT || error("Expected a separate baseline checkout")
readchomp(`git -C $BASELINE rev-parse HEAD`) == BASELINE_SHA || error("Wrong baseline commit")
for root in (BASELINE, CURRENT)
    isempty(readchomp(`git -C $root status --porcelain -- src`)) || error("Dirty source in $root")
end
Threads.nthreads() == 1 || error("Use one Julia thread")
FFTW.set_num_threads(1)

module Before
include(joinpath(Main.BASELINE, "src", "HybridPlasmaPIC.jl"))
end
module After
include(joinpath(Main.CURRENT, "src", "HybridPlasmaPIC.jl"))
end
const OLD = Before.HybridPlasmaPIC
const NEW = After.HybridPlasmaPIC
const REPEATS = 7

# Alternate the order so that a drift of the runner affects both revisions alike.
function compare(old, new)
    old(), new()
    times = (Float64[], Float64[])
    for round = 1:REPEATS, k in (isodd(round) ? (1, 2) : (2, 1))
        GC.gc()
        push!(times[k], @elapsed (k == 1 ? old : new)())
    end
    return map(minimum, times), (@allocated(old()), @allocated(new()))
end

function report(name, old, new, markers)
    (before, after), (old_bytes, new_bytes) = compare(old, new)
    microseconds(t) = round(1e6 * t / markers; digits = 3)
    println((;
        name...,
        before_us_per_marker = microseconds(before),
        after_us_per_marker = microseconds(after),
        speedup = round(before / after; digits = 2),
        before_bytes_per_marker = old_bytes ÷ markers,
        after_bytes_per_marker = new_bytes ÷ markers,
    ))
    return before / after
end

function population(h, ::Type{T}, n, per_cell; scale = 0) where {T}
    D = length(n)
    rng = MersenneTwister(2026)
    g = h.FourierGrid(n, map(k -> T(k) / 2, n))
    ps = h.ParticleSet{D,T}(per_cell * prod(n))
    foreach((x, L) -> x .= L .* rand(rng, T, length(x)), ps.x, g.L)
    foreach(v -> v .= randn(rng, T, length(v)) ./ 8, ps.v)
    ps.weight .= ldexp.((1 .+ rand(rng, T, length(ps.weight))) ./ (8 * per_cell), scale)
    return g, ps
end

function kernels()
    slow = String[]
    for T in (Float32, Float64),
        (shape, n) in ((:CIC, (64,)), (:PCS, (16, 16)), (:CIC, (8, 8, 8)), (:TSC, (8, 8, 8)))

        calls = map((OLD, NEW)) do h
            g, ps = population(h, T, n, 8)
            sums = ntuple(_ -> zeros(Rational{BigInt}, n), 4)
            kernel = getproperty(h, shape)()
            return () -> begin
                foreach(a -> fill!(a, zero(Rational{BigInt})), sums)
                h._deposit_exact_charged_moments!(sums, ps, g, kernel, Val(:periodic))
                sums
            end
        end
        calls[1]() == calls[2]() || error("The exact sums differ for $shape in $n $T")
        name = (; kernel = shape, n, T)
        report(name, calls..., 8 * prod(n)) > 1 || push!(slow, string(name))
    end
    isempty(slow) || error("Slower than the baseline: $(join(slow, ", "))")
    return nothing
end

function gathers()
    n = (8, 8, 8)
    for T in (Float32, Float64), (shape, points) in ((:CIC, 2), (:TSC, 3), (:PCS, 4))
        calls = map((OLD, NEW)) do h
            g, ps = population(h, T, n, 8)
            rng = MersenneTwister(7)
            fields = ntuple(_ -> randn(rng, T, n), 3)
            kernel, stamp = getproperty(h, shape)(), CartesianIndices((points, points, points))
            return () -> map(1:h.nparticles(ps)) do p
                stencil = ntuple(d -> h._stencil1d(kernel, h._particle_cell_position(ps, g, d, p)), 3)
                h._gather_vector_stencil(stencil, n, stamp, T, Val(:periodic), Val(true)) do index
                    map(a -> a[index...], fields)
                end
            end
        end
        isequal(calls[1](), calls[2]()) || error("The gathers differ for $shape $T")
        ratio = report((; gather = shape, n, T), calls..., 8 * prod(n))
        ratio > 1 || error("The $shape $T gather is slower than the baseline")
    end
    return nothing
end

function density_range()
    n = (8, 8, 8)
    for T in (Float32, Float64)
        low, high = exponent(floatmin(T)), exponent(floatmax(T))
        for scale in (low, low + 8, low ÷ 2, 0, high ÷ 2, high - 8, high)
            calls = map((OLD, NEW)) do h
                g, ps = population(h, T, n, 8; scale)
                out = zeros(T, n)
                state() = h._density_with_range!(out, ps, g, h.CIC())
                return (; out, state, run = () -> h.density!(out, ps, g, h.CIC()))
            end
            states = map(c -> c.state(), calls)
            isequal(calls[1].out, calls[2].out) && states[1] == states[2] ||
                error("The densities differ at 2^$scale in $T")
            name = (; density = T, scale, exact = last(states).lost)
            report(name, calls[1].run, calls[2].run, 8 * prod(n))
        end
    end
    return nothing
end

function sheared(h)
    n = (5, 5, 5)
    g = h.FourierGrid(n, (3.0, 3.0, 5.0))
    mesh = h.PeriodicShearGrid(g; amplitude = 0.25)
    p = h.ParticleSet{3,Float64}(prod(n))
    h.load_sheared_uniform!(p, mesh; number_density = 1)
    st = h.ShearedPeriodicHybridPIC(mesh, [p]; Te = 0, div_atol = 1024eps())
    for (m, I) in enumerate(CartesianIndices(n))
        s, c = sincospi(2 * (I[3] - 1) / n[3])
        slope = 2π * 0.25 / 3 * cospi(2 * (I[2] - 1) / n[2])
        st.beta[1][I], st.beta[2][I] = (c - slope * s) / 8, s / 8
        p.v[1][m], p.v[2][m] = c / 16, s / 16
    end
    h.init!(st)
    return st, st.owners, 1 / 64, prod(n)
end

function annulus(h)
    mesh = h.ToroidalAnnulusGrid((3, 3, 3); R0 = 2, r_inner = 1 / 4, r_outer = 1 / 2, T = Float64)
    p = h.ParticleSet{3,Float64}(144; q = 1, m = 1)
    h.load_toroidal_annulus_cold!(p, mesh; number_density = 1, particles_per_cell = (2, 2, 2))
    foreach(v -> v .= 0.2 .* (-1) .^ (1:144), p.v)
    beta0 = h.toroidal_annulus_vacuum_flux(mesh; strength = 1 / 2)
    pressure = (pe0 = fill(1 / 16, mesh.n), pressure_reservoir = (1 / 16, 1 / 16))
    st = h.ToroidalAnnulusHybridPIC(mesh, [p]; beta0, pressure...)
    h.init!(st, st.owners)
    return st, st.owners, 1 / 1024, 144
end

function complete_steps()
    for (name, setup) in ((:sheared, sheared), (:annulus, annulus))
        runs = map((OLD, NEW)) do h
            st, species, dt, markers = setup(h)
            (; st, species, markers, run = () -> h.step!(st, species, dt))
        end
        report((; step = name), runs[1].run, runs[2].run, runs[1].markers)
        a, b = runs
        a.st.step == b.st.step &&
            isequal(a.st.beta, b.st.beta) &&
            all(isequal((p.x, p.v), (q.x, q.v)) for (p, q) in zip(a.species, b.species)) ||
            error("The $name states differ after $(a.st.step) steps")
        # Where the remaining time goes, for choosing the next change.
        Profile.clear()
        @profile foreach(_ -> b.run(), 1:20)
        println("profile of 20 $name steps")
        Profile.print(; format = :flat, sortedby = :count, mincount = 60, C = false)
        # Collection time is charged to the allocation that starts it, so show it apart.
        buffer = IOBuffer()
        Profile.print(
            IOContext(buffer, :displaysize => (10_000, 240));
            format = :flat,
            sortedby = :count,
            mincount = 60,
            C = true,
        )
        foreach(println, filter(contains("gc"), split(String(take!(buffer)), '\n')))
        timed = @timed foreach(_ -> b.run(), 1:20)
        println((; step = name, collection_share = round(timed.gctime / timed.time; digits = 3)))
    end
    return nothing
end

density_range()
complete_steps()
kernels()
gathers()
println("Both revisions returned identical results")
