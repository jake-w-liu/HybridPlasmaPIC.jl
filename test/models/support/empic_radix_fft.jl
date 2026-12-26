const RADIX = control(; spectral_plan = :fixed_radix2_v1, h_max = 1 / 8)

@testset "A fixed plan transforms a translated impulse, $T" for T in (Float32, Float64)
    for n in ((8,), (4, 8), (2, 1, 8), (8, 4, 2))
        g = FourierGrid(n, ntuple(d -> T(3 / 2^d), length(n)))
        # Use the same factory as the controller. No particle steps are needed
        # to check the directions, axis strides or normalization of the DFT.
        grid = H._ec_fixed_grid(g)
        @test grid.cbuf !== g.cbuf
        @test grid.kvec[1] !== g.kvec[1]
        data = zeros(Complex{T}, n)
        position = ntuple(d -> mod(2d - 1, n[d]), length(n))
        impulse = complex(T(3 / 8), T(-1 / 4))
        data[(position .+ 1)...] = impulse
        # Each radix-2 level applies a rounded root, a complex product and
        # a sum. Allow eight eps per level including reference rounding.
        limit = 8 * trailing_zeros(prod(n)) * eps(T) * abs(impulse)
        for (plan, sign, scale) in ((grid.plan, -1, 1), (grid.iplan, 1, prod(n)))
            answer = map(CartesianIndices(data)) do I
                phase = sum(d -> (I[d] - 1) * position[d] / n[d], eachindex(n))
                impulse * cispi(sign * 2phase) / scale
            end
            buffer = copy(data)
            @test plan * buffer === buffer
            @test maximum(abs, answer - buffer) <= limit / scale
        end
    end
end

@testset "A vacuum mode follows the transfer polynomial with fixed transforms" begin
    # The zero-weight tracer contributes no source. For initial Ey = cos(kx),
    # Bz = 0, Maxwell gives dBz/dt = k sin(kx). Euler–Heun adds the quadratic
    # term in Ey. A second trapezoidal correction adds the cubic term in Bz.
    for pair in (:projected_euler_heun_v1, :projected_euler_heun_icn_v1)
        run = marker(; start = false, error_control = (; RADIX..., pair))
        es = first(run)
        h, n = 1 / 16, only(es.g.n)
        phase = 6 .* (0:(n-1)) ./ n
        es.Ey .= cospi.(phase)
        init_empic!(run...)
        step_empic!(run..., h)
        z = 6pi * h / only(es.g.L)
        magnetic = pair === :projected_euler_heun_v1 ? z : z - z^3 / 4
        # At most three curls, two transforms per curl and log2(n) levels.
        limit = 3 * 2 * trailing_zeros(n) * 8eps(Float64)
        @test maximum(abs, es.Ey - (1 - z^2 / 2) .* cospi.(phase)) <= limit
        @test maximum(abs, es.Bz - magnetic .* sinpi.(phase)) <= limit
    end
end

@testset "Fixed and native coupled histories cannot exchange plans" begin
    fixed() = line(; error_control = RADIX)
    check_restart(fixed, (run...) -> step_empic!(run..., 1 / 16))
    native, locked = line(), fixed()
    for run in (native, locked)
        step_empic!(run..., 1 / 16)
    end
    st = first(locked)
    @test st.g === st.collection.stage.g
    @test H._checkpoint_state(locked...).schema_version == 28
    @test H._checkpoint_state(native...).schema_version == 4
    @test electromagnetic_diagnostics(locked...).cumulative_costs ==
          electromagnetic_diagnostics(native...).cumulative_costs
    set_empic1d_schedule!(st; error_control = (; RADIX..., h_max = 1 / 16))
    in_directory() do directory
        path = joinpath(directory, "record")
        for (source, destination) in ((native, locked), (locked, native))
            proposal = first(source).collection.schedule.control
            check_rejected(
                () -> set_empic1d_schedule!(first(destination); error_control = proposal),
                "must match construction",
                destination...,
            )
            save_checkpoint(path, source...)
            conflict = "coupled saved pair"
            check_rejected(() -> load_checkpoint!(destination..., path), conflict, destination...)
            archive_run(path, source...; rng_seed = 1)
            check_rejected(() -> load_archive!(destination..., path), conflict, destination...)
        end
        before = saved_state(locked...)
        roots = st.g.plan.table.roots[1]
        old = roots[2]
        roots[2] += 1
        message = "plan or roots changed"
        check_inputs(
            message => () -> step_empic!(locked..., 1 / 16),
            message => () -> electromagnetic_diagnostics(locked...),
            message => () -> H._checkpoint_state(locked...),
            message => () -> load_archive!(locked..., path),
        )
        roots[2] = old
        @test isempty(differences(saved_state(locked...), before))
    end
    check_damage(
        locked,
        "coupled saved pair" => put(4, :schema_version),
        "spectral operator signature" => put("changed", :spectral_signature),
    )
end

@testset "Only continuous coupled proposals can select a fixed radix-2 grid" begin
    es, species = marker(; start = false, error_control = RADIX)
    g = FourierGrid((6,), (4.0,))
    make(grid) = EMPIC1D(grid, species; species_dt = [1], event_budget = 4, error_control = RADIX)
    bad(extra) = marker(; start = false, error_control = merge(RADIX, extra))
    check_inputs(
        "power-of-two axes" => () -> make(g),
        "requires its coupled plan policy" => () -> EMPIC1D(es.g, species),
        "supported projected-pair proposal" => () -> bad((spectral_plan = :unknown,)),
        "supported projected-pair proposal" => () -> bad((extended_spectral_range = true,)),
        "plan, roots and array sizes" => () -> es.g.plan * zeros(ComplexF64, 4),
        "aliases the plan" => () -> es.g.plan * es.g.plan.table.roots[1],
    )
end
