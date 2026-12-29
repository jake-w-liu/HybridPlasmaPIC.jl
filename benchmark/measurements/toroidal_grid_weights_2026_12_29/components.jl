include("science.jl")
const H = HybridPlasmaPIC
const REVISED = isdefined(H, :_tg_weights)
stencil(g) = REVISED ? H._tg_weights(g) : nothing

function positions(g, x, weights)
    return REVISED ? [H._tg_shape(g, y, weights) for y in x] : [H._tg_shape(g, y) for y in x]
end

function scatter(g, metrics, cfg, shapes, v, weights)
    return REVISED ? H._tg_moments(g, metrics, cfg, shapes, v, weights) :
           H._tg_moments(g, metrics, cfg, shapes, v)
end

function gather(g, F, shapes, out, weights)
    for p in eachindex(shapes)
        out[p] = REVISED ? H._tg_gather(g, F, shapes[p], weights) : H._tg_gather(g, F, shapes[p])
    end
    return out
end

function costs()
    g = ToroidalGrid(R0, 1, 8, 32, 32)
    p = random_load(8192, 247)
    st = ToroidalHybridPIC(g, p; toroidal_field = TOROIDAL, background_charge_density = 0.5)
    fields = toroidal_hybrid_snapshot(st)
    cfg, x, v = st.configuration, st.state.x, st.state.v
    out = similar(v)
    for trial = 0:5
        sample(label, f) = begin
            result = @timed f()
            trial > 0 &&
            println(join((label, trial, result.time, result.bytes, Sys.maxrss()), '\t'))
            result.value
        end
        metrics = sample("metrics", () -> toroidal_metrics(g))
        weights = sample("weights", () -> stencil(g))
        shapes = sample("map", () -> positions(g, x, weights))
        moments = sample("deposit", () -> scatter(g, metrics, cfg, shapes, v, weights))
        values = sample("gather", () -> gather(g, fields.electric, shapes, out, weights))
        @assert moments == (fields.density, fields.ion_current)
        work = sum(p.weight[i] * dot(v[i], values[i]) for i in eachindex(x))
        @assert abs(work - toroidal_hybrid_diagnostics(st).ion_power) < 1e-12
    end
end

function controls()
    for (n, m, l) in ((3, 5, 4), (4, 8, 3), (8, 15, 3))
        g = ToroidalGrid(R0, 1, n, m, l)
        metrics = toroidal_metrics(g)
        p = deterministic(g, 8)
        st = ToroidalHybridPIC(g, p; toroidal_field = TOROIDAL)
        cfg, x, v = st.configuration, st.state.x, st.state.v
        for case in (REVISED ? (:method, :radial, :angular, :axis) : (:method,))
            w = stencil(g)
            case == :radial && fill!(w.radial, (0.0, 0.0))
            case == :angular && fill!(w.polar, (0.0, 0.0))
            case == :axis && fill!(w.fan, 0.0)
            shapes = positions(g, x, w)
            rho, _ = scatter(g, metrics, cfg, shapes, v, w)
            volume = metrics.volume[1, :]
            first = sum(rho[1, :, :] .* volume) / (sum(volume) * l)
            peak = maximum(abs, rho .- 1)
            println(n, " ", case, " mean first ring ", first, " maximum error ", peak)
            if REVISED && case == :method
                @test peak <= 512eps()
            elseif !REVISED
                @test first ≈ 13 / 12 rtol = 512eps()
            else
                @test peak > 1e-4
            end
        end
    end
end

# Compare the fused lower-limit test with the individual product checks.
# Overflow is caught by the separate test of the accumulated cells.
function range_controls(T)
    smallest = nextfloat(zero(T))
    bound = 2floatmin(T)
    special = T[
        0,
        -0.0,
        smallest,
        floatmin(T),
        prevfloat(bound),
        bound,
        nextfloat(bound),
        0.5,
        -1,
        2,
        floatmax(T),
    ]
    rng = Xoshiro(247)
    bits = T == Float32 ? UInt32 : UInt64
    random_value() = begin
        x = reinterpret(T, rand(rng, bits))
        isfinite(x) ? x : zero(T)
    end
    result(dq, v) = begin
        products = dq .* v
        expected =
            dq >= bound &&
            all(isfinite, products) &&
            all(d -> iszero(v[d]) || abs(products[d]) >= bound, 1:3)
        actual = dq * H._tg_least_factor(v) >= bound && all(isfinite, products)
        actual == expected
    end
    @test all(
        result(abs(dq), (a, b, c)) for dq in special, a in special, b in special, c in special
    )
    @test all(result(abs(random_value()), ntuple(_ -> random_value(), 3)) for _ = 1:65536)
end

println("Julia ", VERSION, " CPU ", Sys.CPU_NAME, " threads ", Threads.nthreads())
println("operation\ttrial\tseconds\tallocated_bytes\tprocess_peak_bytes")
costs()
@testset "Uniform physical deposition" begin
    controls()
    if REVISED
        range_controls(Float32)
        range_controls(Float64)
    end
end
