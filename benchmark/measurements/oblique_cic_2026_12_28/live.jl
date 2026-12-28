# Rebuild both cell diagnostics through the production pressure operator,
# divergence operator and CIC gather on the four pinned short histories.
include("gather.jl")

function reader(d)
    L = (24.0, 4.0)
    nx, ny = Int.(L ./ d)
    op = MixedShockOperators((nx + 1, ny), L)
    # A uniform, stationary dummy population provides a valid workspace
    # to evaluate pressure alone. Each file supplies its own live n and B.
    ions = ParticleSet{2,Float64}(4 * nx * ny; q = 1.0, m = 1.0)
    for (p, (i, j, _)) in enumerate(Iterators.product(1:nx, 1:ny, 1:4))
        ions.x[1][p], ions.x[2][p] = (i - 0.5) * d, (j - 0.5) * d
    end
    ions.weight .= d^2 / 4
    assign_global_particle_ids!(ions)
    inactive = OpenHallReservoir(1.0, -1.0, 0.0)
    st = OpenHallHybrid(
        op,
        HybridModel(PolytropicElectrons(0.25, 1.0, 5 / 3)),
        [ions],
        [(inactive, inactive)];
        rng = Xoshiro(1),
        pressure_force = :enthalpy_gradient,
        targets = ((0.0, 0.0), (0.0, 0.0)),
        max_levels = 12,
        max_births = 1000,
        max_particles = 100000,
        max_draws = 10000,
    )
    init!(st, [ions])
    HP._open_hall_reserve!(st, [ions])
    return st
end

function process(st, path)
    nx, ny = st.op.n
    d = st.op.dx[1]
    x = st.op.coordinates[1]
    sums = zeros(2, 2)
    count = zeros(Int, 2, 2)
    maxdiv = maxcurl = 0.0
    open(path, "r") do io
        for t = 0:24
            fields = ntuple(_ -> read!(io, zeros(nx, ny)), 4)
            means = ntuple(_ -> read!(io, zeros(nx)), 3)
            t < 16 && continue
            bx, by, bz, n = fields
            E, rate = isolated(st, n, :enthalpy_gradient)
            div = zeros(nx, ny)
            mixed_divergence!(div, (bx, by, bz), st.op)
            maxdiv = max(maxdiv, rms(div))
            maxcurl = max(maxcurl, rms(rate))
            front = _oblique_front((; time = t / 4, x, B = means[1]))
            # Circulation of (-By, Bx) is outward flux. A constant offset
            # has zero circulation.
            work = circulation(st, E; trim = 0)
            flux = circulation(st, (-by, bx, bz); trim = 0)
            for (zone, (left, right)) in enumerate(((-3, 3), (3, 11)))
                lo = searchsortedfirst(x, front + left)
                hi = lo + Int((right - left) / d) - 1
                @test 1 < lo < hi < nx - 1
                for (channel, a) in enumerate((work, flux))
                    block = view(a, lo:hi, :)
                    sums[zone, channel] += sum(abs2, block)
                    count[zone, channel] += length(block)
                end
            end
        end
        @test eof(io)
    end
    @test maxdiv < 1e-11
    @test maxcurl < 1e-12
    return sqrt.(sums ./ count), maxdiv, maxcurl
end

@testset "Production CIC on short histories" begin
    @test Threads.nthreads() == BLAS.get_num_threads() == 1
    @test VERSION == v"1.13.5" && Base.ENDIAN_BOM == 0x04030201
    reference = readlines(joinpath(@__DIR__, "edges.txt"))[7:end]
    @test length(reference) == 16
    files = readlines(joinpath(@__DIR__, "..", "oblique_upstream_2026_12_28", "files.tsv"))
    pins = Dict(split(row, '\t')[1] => split(row, '\t')[2] for row in files[2:end])
    for seed in (1, 7), (d, markers) in ((0.5, 64), (0.25, 20))
        name = "s$(seed)_h$(d)_p$(markers)_r1_e0.0.bin"
        path = joinpath(only(ARGS), name)
        @test bytes2hex(open(sha256, path)) == pins[name]
        result, maxdiv, maxcurl = process(reader(d), path)
        for (i, zone) in enumerate(("ramp", "upstream")),
            (j, field) in enumerate(("pressure", "magnetic"))

            line = only(filter(s -> startswith(s, "$seed $d $zone $field "), reference))
            expected = parse.(Float64, split(line)[5:6])
            @test abs(result[i, j] - expected[1]) < 5.1e-9
            @test abs(result[i, j] / d^2 - expected[2]) < 5.1e-9
        end
        println((; name, maxdiv, maxcurl))
    end
end
