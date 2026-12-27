# Independent geometry checks and fresh-process restart. See README.md.
using HybridPlasmaPIC, SHA, LinearAlgebra, Serialization, Test
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
const metric = :slab_moments
const dimensions = (3.0, 1.5, 2.25)

function cavity()
    rates = (1 / dimensions[1]^2, 1 / dimensions[2]^2)
    uniform(n) = sum(rates) * (2n * sinpi(1 / 2n) / pi)^2
    defects = map((1, 2)) do k
        corner = Tuple((0, Tuple(i)) for i in CartesianIndices((k, k, k)))
        mesh = CartesianAMRHierarchy((2k, 2k, 2k), dimensions, corner; periodic = false)
        t = AdaptiveYeeTopology(mesh)
        wave(e) = prod(d -> sinpi(Float64(e.lower[d]) / dimensions[d]), 1:2)
        e = [a.axis == 3 ? wave(a) * Float64(a.upper[3] - a.lower[3]) : 0.0 for a in t.edges]
        f = init!(AdaptiveMaxwellVacuum(t; metric), e, adaptive_yee_curl(t, e))
        d = adaptive_maxwell_diagnostics(f)
        squared = Float64(d.magnetic_energy / d.electric_energy) / pi^2
        println((; k, lower = uniform(2k), squared, upper = uniform(4k)))
        @test uniform(2k) < squared < uniform(4k)
        sum(rates) - squared
    end
    ratio = defects[1] / defects[2]
    @test ratio > 3.5
    println((; ratio))
end

function masks()
    # Each bit refines one of the six neighbours of the centre leaf.
    neighbors = [Base.setindex((2, 2, 2), x, i) for x in (1, 3) for i = 1:3]
    for mask = 0:63
        refs = Tuple((0, p) for (i, p) in enumerate(neighbors) if !iszero(mask & (1 << (i - 1))))
        mesh = CartesianAMRHierarchy((3, 3, 3), dimensions, refs; periodic = true)
        t = AdaptiveYeeTopology(mesh)
        f = AdaptiveMaxwellVacuum(t; metric)
        cell = only(findall(==((0, (2, 2, 2))), t.addresses))
        for (direction, form) in enumerate((f._hodge.electric, f._hodge.magnetic))
            block = form.blocks[cell]
            m = H._ayh_leaf_matrix(form, cell, nothing)
            @test issymmetric(m)
            # Compare independent local matrices with the integer global
            # assembly and check the two certified CFL bounds.
            x = Q[mod(i, 23) - 11 for i in eachindex(form.directions)]
            @test dot(x[block.entities], m * x[block.entities]) == H._ayh_leaf_square(form, x, cell)
            value = H._ayh_square(form, x)
            @test value == sum(H._ayh_leaf_square(form, x, j) for j in eachindex(form.blocks))
            @test value > 0
            if direction == 1
                w, k = H._ayh_cfl_electric(form)
                @test k * value >= sum(w .* x .^ 2)
            else
                w, k = H._ayh_cfl_magnetic(form)
                @test value <= k * sum(w .* x .^ 2)
            end
        end
        GC.gc(false)
    end
end

function fresh(mode, dir)
    for T in (Float32, Float64)
        mesh = CartesianAMRHierarchy((2, 2, 2), T.(dimensions), ((0, (1, 1, 1)),); periodic = true)
        t = AdaptiveYeeTopology(mesh)
        medium = T == Float32 ? (permittivity = 2, permeability = 3) : (;)
        make() = AdaptiveMaxwellVacuum(t; metric, medium...)
        advance!(model) = step!(model, T(2^-11))
        raw, archive, next = map(s -> joinpath(dir, string(T, s)), (".bin", ".archive", ".next"))
        if mode == "write"
            e = Q[mod(i, 5) / 8 for i in eachindex(t.edges)]
            m = advance!(init!(make(), e, adaptive_yee_curl(t, e)))
            save_checkpoint(raw, m)
            archive_run(archive, m; rng_seed = 3)
            serialize(next, H._checkpoint_state(advance!(m)))
        elseif mode == "read"
            expected = deserialize(next)
            for (load!, p) in ((load_checkpoint!, raw), (load_archive!, archive))
                m = make()
                load!(m, p)
                @test isequal(H._checkpoint_state(advance!(m)), expected)
                old = AdaptiveMaxwellVacuum(t; medium...)
                state = H._checkpoint_state(old)
                @test_throws "policy, phase or precision differs" load!(old, p)
                @test isequal(state, H._checkpoint_state(old))
            end
        else
            error("expected write or read")
        end
    end
end

function main()
    mode = first(ARGS)
    println((;
        mode,
        VERSION,
        cpu = Sys.CPU_NAME,
        threads = Threads.nthreads(),
        blas = BLAS.get_num_threads(),
        digest = bytes2hex(sha256(replace(read(@__FILE__, String), "\r\n" => "\n"))),
    ))
    run = @timed @testset "metric $mode" begin
        if mode == "geometry"
            cavity()
            masks()
        else
            fresh(mode, ARGS[2])
        end
    end
    println((;
        seconds = run.time,
        bytes = run.bytes,
        compile = run.compile_time,
        rss_B = Int(Sys.maxrss()),
    ))
end
main()
