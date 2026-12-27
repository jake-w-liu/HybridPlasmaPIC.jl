# Independent finite-dimensional checks for refined parents at two depths.
using HybridPlasmaPIC, LinearAlgebra, SHA, Test, Serialization
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
const Z = Q(0)
const split = :parent_moments
const metric = :slab_moments
const dt = 1 / 4096
const common = joinpath(@__DIR__, "..", "adaptive_gauss_wave_2026_12_27")
include(joinpath(common, "operators.jl"))

function deep(periodic)
    refs = [(0, (i, j, k)) for i in (1, 3) for j = 1:2 for k = 1:2]
    push!(refs, (1, (1, 1, 1)))
    mesh = CartesianAMRHierarchy((3, 2, 2), (1.5, 3.0, 2.5), Tuple(refs); periodic)
    return AdaptiveYeeTopology(mesh)
end

# Recover both physical forms directly by projection. Each leaf basis
# is independent of the sparse kick and the integer product code.
function leaf(form, i)
    b = form.blocks[i]
    ids = b.entities
    R = [form.directions[j] == d ? Float64(form.measures[j]) : 0.0 for j in ids, d = 1:3]
    U = [Float64(q[d]) for q in b.consistency, d = 1:3]
    V = Float64(b.volume)
    P = I - R * U' / V
    s = form.scales === nothing ? 1.0 : Float64(form.scales[i])
    M = s * (U * U' / V + P' * Diagonal(Float64.(b.weights)) * P)
    return (; ids, R, M, V, s)
end

function matrices(form)
    count = length(form.directions)
    total = zeros(count, count)
    cells = [leaf(form, i) for i in eachindex(form.blocks)]
    for c in cells
        total[c.ids, c.ids] += c.M
    end
    @test isposdef(Symmetric(total))
    return total, cells
end

function reference(t, cells, depth)
    n = length(t.faces)
    matrix = zeros(n, n)
    parents = Dict{NTuple{3,Int},Vector{Int}}()
    for (i, (level, index)) in enumerate(t.addresses)
        if level <= depth
            c = cells[i]
            matrix[c.ids, c.ids] += c.M
        else
            ancestor = cld.(index, 2^(level - depth))
            push!(get!(Vector{Int}, parents, ancestor), i)
        end
    end
    for group in values(parents)
        U = zeros(n, 3)
        G = zeros(3, 3)
        for i in group
            c = cells[i]
            K = c.R / c.s
            U[c.ids, :] += c.M * K
            G += K' * c.M * K
        end
        matrix += U * (G \ U')
    end
    return matrix
end

function kick(m, b, band)
    f = m._field
    d = zeros(Q, length(f.electric))
    scratch = (zero(b), zeros(Q, 3), zeros(Q, 3))
    H._amr_maxwell_kick!(f, d, b, band, scratch, one(Q))
    return d
end

function faults(m, stationary, x, electric)
    # Isolate the three physical changes. Each trial starts with a
    # separate copy of the same exact coefficients and cochains.
    t = m._field.topology
    omitted = deepcopy(m)
    for band in omitted._levels
        empty!(band.moments.added)
        empty!(band.moments.removed)
    end
    uniform = Q.(m._field._hodge.magnetic.measures)
    unit = AdaptiveMaxwellMultirate(t; dt, metric)
    @test all(iszero, H._amv_adjoint_curl_load(unit._field, uniform))
    @test any(band -> any(!iszero, kick(unit, uniform, band)), unit._levels)
    @test any(band -> any(!iszero, kick(omitted, stationary, band)), omitted._levels)

    signed = deepcopy(m)
    band = last(signed._levels)
    # Reverse one subtraction without touching the preceding positive rows.
    flipped = [
        H._AdaptiveMaxwellMoment(p.faces, [e => -q for (e, q) in p.curl], p.weight) for
        p in band.moments.removed
    ]
    signed._levels[end] = H._AdaptiveMaxwellLevel(
        band.level,
        band.subdivisions,
        band.leaves,
        band.faces,
        band.frequency_bound,
        H._AdaptiveMaxwellMoments(band.moments.added, flipped),
    )
    load = sum(band -> kick(signed, x, band), signed._levels)
    @test load != m._field._speed_squared * H._amv_adjoint_curl_load(m._field, x)

    geometric = deepcopy(m)
    for band in geometric._levels
        terms = band.moments.added
        volume = prod(Q.(t.L)) / (prod(t.nbase) * 8^band.level)
        for (i, p) in enumerate(terms)
            terms[i] = H._AdaptiveMaxwellMoment(p.faces, p.curl, volume)
        end
    end
    @test any(band -> any(!iszero, kick(geometric, stationary, band)), geometric._levels)
    # The unstabilized CFL comparison D/2 fails with the scaled diagonal.
    wrong = Diagonal(Float64.(m._field._hodge.electric.diagonal) ./ 2)
    @test eigmin(Symmetric(electric - wrong)) < 0
end

function spectral(m, stationary)
    f = m._field
    t = f.topology
    h = f._hodge
    e, _ = matrices(h.electric)
    b, cells = matrices(h.magnetic)
    free = h.free_edges
    C = zeros(length(t.faces), length(t.edges))
    for (i, face) in enumerate(t.faces), (edge, sign) in face.edges
        C[i, edge] += sign
    end
    C = C[:, free]
    E = Symmetric(e[free, free])
    w, k = H._ayh_cfl_electric(h.electric)
    @test isposdef(Symmetric(e - Diagonal(Float64.(w) ./ k)))
    w, k = H._ayh_cfl_magnetic(h.magnetic)
    @test isposdef(Symmetric(Float64(k) * Diagonal(Float64.(w)) - b))
    previous = zero(b)
    x = Q[(mod(19i, 31) - 15) // 8 for i in eachindex(t.faces)]
    total = zeros(Q, length(t.edges))
    for band in m._levels
        upper = reference(t, cells, band.level)
        band_mass = upper - previous
        previous = upper
        smallest = eigmin(Symmetric(band_mass))
        # The exact band is semidefinite. Dense projection and LAPACK
        # round, so scale the backward error with dimension and row norm.
        tolerance = 64 * length(x) * eps(Float64) * opnorm(b, Inf)
        @test smallest >= -tolerance
        load = kick(m, x, band)
        @test all(iszero, load[.!free])
        actual = Float64.(load[free])
        expected = f.c^2 * C' * band_mass * Float64.(x)
        @test norm(actual - expected, Inf) <=
              tolerance * opnorm(C', Inf) * f.c^2 * norm(Float64.(x), Inf)
        total += load
        spectrum = eigvals(Symmetric(f.c^2 * C' * band_mass * C), E)
        largest = maximum(spectrum)
        bound = Float64(band.frequency_bound)
        @test largest <= bound
        @test (m.dt / band.subdivisions)^2 * bound < 4
        println((;
            f.metric,
            band.level,
            smallest,
            largest,
            bound,
            residual = norm(actual - expected, Inf),
        ))
    end
    @test total == f._speed_squared * H._amv_adjoint_curl_load(f, x)
    @test previous == b
    f.metric == metric && all(t.periodic_axes) && faults(m, stationary, x, e)
end

function trajectory()
    t = deep((true, true, true))
    e = Q[(mod(13i, 17) - 8) // 16 for i in eachindex(t.edges)]
    b = adaptive_yee_curl(t, e)
    for form in (:standard, :slab_moments), policy in (:leaf, :parent_moments)
        GC.gc()
        make() = AdaptiveMaxwellMultirate(t; dt, split = policy, metric = form)
        setup = @timed init!(make(), e, b)
        m = setup.value
        first = @timed step!(m)
        second = @timed step!(m)
        diagnostics = @timed adaptive_maxwell_diagnostics(m)
        r = diagnostics.value
        @test r.finest_step == 8 && r.step == 2
        @test r.initial_energy + r.splitting_work + r.rounding_work ==
              r.electric_energy + r.magnetic_energy
        @test r.electric != e && r.magnetic != b
        println((;
            form,
            policy,
            leaves = length(t.addresses),
            plan_bytes = Base.summarysize(m._levels),
            rss_B = Int(Sys.maxrss()),
            split_work = Float64(r.splitting_work),
        ))
        for (name, measurement) in pairs((; setup, first, second, diagnostics))
            println((; name, measurement.time, measurement.bytes, measurement.compile_time))
        end
        flush(stdout)
    end
end

function geometry()
    for periodic in ((true, true, true), (false, true, true)), form in (:standard, :slab_moments)
        GC.gc()
        t = deep(periodic)
        # Unit H along z with a tangential B jump inside a refined parent.
        mu(x) = 1 // 4 <= x < 1 // 2 ? 3 : 1
        permeability = [mu((a[1] - 1) // 2^(level + 1)) for (level, a) in t.addresses]
        permittivity = [1 + mod(i, 3) for i in eachindex(t.addresses)]
        m = AdaptiveMaxwellMultirate(
            t;
            dt,
            c = 3 / 2,
            split,
            metric = form,
            permittivity,
            permeability,
        )
        _, da = areas(t)
        b = Q[f.axis == 3 ? mu(f.lower[1]) * da[i] : 0 for (i, f) in enumerate(t.faces)]
        @test all(iszero, adaptive_yee_divergence(t, b))
        @test all(iszero, H._amv_adjoint_curl_load(m._field, b))
        @test all(band -> all(iszero, kick(m, b, band)), m._levels)
        init!(m, zeros(length(t.edges)), b)
        staged = @timed step!(m)
        r = adaptive_maxwell_diagnostics(m)
        @test all(iszero, r.electric) && r.magnetic == b
        @test iszero(r.splitting_work) && iszero(r.rounding_work)
        @test r.finest_step == 4 && length(r.level_intervals) == 3
        println((;
            periodic,
            form,
            leaves = length(t.addresses),
            stationary_seconds = staged.time,
            bytes = staged.bytes,
            compile = staged.compile_time,
            plan_bytes = Base.summarysize(m._levels),
            rss_B = Int(Sys.maxrss()),
        ))
        spectral(m, b)
        flush(stdout)
    end
end

function restart(mode, dir)
    for T in (Float32, Float64), sourced in (false, true)
        mesh = CartesianAMRHierarchy((2, 2, 2), T.((2, 3, 1)), ((0, (1, 1, 1)),); periodic = true)
        t = AdaptiveYeeTopology(mesh)
        make(; choices...) = AdaptiveMaxwellMultirate(t; dt, sourced, split, metric, choices...)
        e = Q[(mod(11i, 17) - 8) // 16 for i in eachindex(t.edges)]
        b = adaptive_yee_curl(t, e)
        q = zeros(Q, length(t.vertices))
        impulse = e / 256
        current =
            sourced ? AdaptiveYeeCurrent(t, q, q - H._amv_nodal_divergence(t, impulse), impulse) :
            nothing
        function opening()
            m = make(; partitions = 2)
            init!(m, e, b, sourced ? q : nothing)
            step!(m)
            return m
        end
        for pending in (false, true)
            path = joinpath(dir, "$T-$sourced-$pending")
            function advance!(m)
                pending && return advance_maxwell_subcycles!(m)
                return step_maxwell!(m, dt, current)
            end
            if mode == "write"
                m = opening()
                pending && advance_maxwell_subcycles!(m, 1, current)
                save_checkpoint(path, m)
                archive_run(path * ".run", m)
                serialize(path * ".expected", adaptive_maxwell_diagnostics(advance!(m)))
            else
                @assert mode == "read"
                expected = deserialize(path * ".expected")
                for (load, name) in ((load_checkpoint!, path), (load_archive!, path * ".run"))
                    fresh = make()
                    load(fresh, name)
                    @test isequal(adaptive_maxwell_diagnostics(advance!(fresh)), expected)
                    for other in (make(; split = :leaf), make(; metric = :standard))
                        before = adaptive_maxwell_diagnostics(other)
                        @test_throws ArgumentError load(other, name)
                        @test isequal(adaptive_maxwell_diagnostics(other), before)
                    end
                end
            end
            println((; mode, T, sourced, pending, rss_B = Int(Sys.maxrss())))
            flush(stdout)
        end
    end
end

function main()
    root = dirname(dirname(pathof(H)))
    sources = sort([
        joinpath(dir, file) for (dir, _, files) in walkdir(joinpath(root, "src")) for
        file in files if occursin(r"^adaptive_(maxwell|yee).*\.jl$", file)
    ])
    digest = bytes2hex(sha256(join(replace(read(f, String), "\r\n" => "\n") for f in sources)))
    println((;
        VERSION,
        cpu = Sys.CPU_NAME,
        digest,
        threads = Threads.nthreads(),
        blas = BLAS.get_num_threads(),
    ))
    result = @timed @testset "parent moments" begin
        if first(ARGS) == "geometry"
            geometry()
        elseif first(ARGS) == "trajectory"
            trajectory()
        else
            restart(ARGS...)
        end
    end
    println((;
        seconds = result.time,
        bytes = result.bytes,
        compile = result.compile_time,
        rss_B = Int(Sys.maxrss()),
    ))
end
main()
