# Run each mode with a separate project developed against the revision under test.
using HybridPlasmaPIC, LinearAlgebra, Random, Statistics, Test
const H = HybridPlasmaPIC
BLAS.set_num_threads(1)
H.FFTW.set_num_threads(1)
@assert Threads.nthreads() == 1

# The exact sum here is zero. Three successive partial cancellations each
# remove about a third of a significand. The first cloud loses its unit term.
function stationary(::Type{T}, D) where {T}
    p = precision(T)
    a, b, c = ldexp.(one(T), (p, round(Int, 2p / 3), round(Int, p / 3)))
    rows = [ParticleSet{D,T}(n; q, m = 1) for (q, n) in ((1, 2), (-1, 1), (-1, 1), (-1, 1))]
    rows[1].weight .= (a, one(T))
    rows[2].weight[1] = a - b
    rows[3].weight[1] = b - c
    rows[4].weight[1] = c + 1
    Q = Rational{BigInt}
    @assert iszero(sum(ps -> Q(ps.q) * sum(Q, ps.weight), rows))
    return rows
end

function deposit(::Type{T}, dims::NTuple{D,Int}, mode) where {T,D}
    g = FourierGrid(dims, T.(dims))
    count = 16_384
    rng = Xoshiro(918)
    n = mode === :pair ? 2 : 4
    rows = [ParticleSet{D,T}(count; q = isodd(i) ? 1 : -1, m = 1) for i = 1:n]
    for ps in rows
        ps.weight .= T(prod(dims) / count)
        for d = 1:D
            ps.x[d] .= T(dims[d]) .* rand(rng, T, count)
        end
    end
    if mode === :cascade
        # Keep all other markers away from the origin's CIC support.
        for (ps, cloud) in zip(rows, stationary(T, D))
            ps.x[1] .= 1 .+ (dims[1] - 2) .* rand(rng, T, count)
            idx = eachindex(cloud.weight)
            ps.weight[idx] .= cloud.weight
            foreach(x -> fill!(view(x, idx), zero(T)), ps.x)
            ps.q = cloud.q
        end
    end
    rho = zeros(T, dims)
    density = similar(rho)
    run!() = H._charge_density_sum!(rho, density, rows, g, CIC())
    foreach(_ -> run!(), 1:3)
    GC.gc()
    bytes = @allocated run!()
    trials = map(1:7) do _
        seconds = @elapsed for _ = 1:5
            run!()
        end
        seconds * 2e5
    end
    println((; T, dims, mode, bytes, us = median(trials), trials, origin = first(rho)))
    flush(stdout)
    @test all(isfinite, rho)
    mode === :cascade && @test iszero(first(rho))
end

function setup(::Type{T}, mode) where {T}
    species = stationary(T, 1)
    if mode === :permuted
        species[3], species[4] = species[4], species[3]
    end
    tracer = ParticleSet{1,T}(1; q = 1, m = 1)
    tracer.weight[1], tracer.x[1][1] = zero(T), one(T)
    push!(species, tracer)
    for (i, ps) in enumerate(species)
        ps.id .+= 10i
    end
    mobile, c = [false, false, false, false, true], 2
    g = FourierGrid((3,), (T(3),))
    if mode === :implicit
        return ImplicitEMPICStepper(g, CIC(), species; c, mobile), species
    elseif mode === :explicit
        return EMPIC(g, species; c, mobile), species
    end
    atol = (x = 1 / 2, v = 1 / 2, E = 1 / 2, B = 1 / 2, clock = 1e-13)
    proposal = (
        pair = :projected_euler_heun_v1,
        metric = :component_max_v1,
        domain = :cic_tsc_continuous_v1,
        atol = atol,
        rtol = map(zero, atol),
        h_min = 1 / 1024,
        h_max = 1 / 4,
        max_trials = 1000,
        max_force_evals = 10_000,
        max_deposits = 100_000,
        max_fft_calls = 100_000,
        max_report_cells = 1_000_000,
    )
    error_control = mode === :legacy ? proposal : (; proposal..., source_projection = :stable_v1)
    species_dt = [0, 0, 0, 0, 1]
    es = EMPIC(g, species; c, mobile, species_dt, event_budget = 64, error_control)
    return es, species
end

# Pass an empty directory to the original writer and reuse it in a fresh
# process with the new reader. Only the stable run with a false charge
# should fail admission. Check the complete saved state around rejection.
function history(T, mode, action, directory)
    st, species = setup(T, mode)
    init_empic!(st, species)
    h = T(1 / 32)
    step_empic!(st, species, h)
    paths = joinpath.(directory, ("$T-$mode.chk", "$T-$mode.run"))
    if action == "write"
        save_checkpoint(paths[1], st, species)
        archive_run(paths[2], st, species; rng_seed = 918)
        @test iszero(st.rho_np1) == (mode === :permuted)
    else
        @assert action == "read"
        step_empic!(st, species, h / 2)
        saved = H._checkpoint_state(st, species)
        for (read!, file) in zip((load_checkpoint!, load_archive!), paths)
            if mode === :stable
                @test_throws "coupled ending charge/source differs" read!(st, species, file)
            else
                read!(st, species, file)
                @test st.time[] == h
                step_empic!(st, species, h / 2)
            end
            @test H._ec_identical(saved, H._checkpoint_state(st, species))
        end
    end
    println((; T, mode, action, rho = st.rho_np1, velocity = only(last(species).v[1])))
    flush(stdout)
end

function field(::Type{T}, mode) where {T}
    implicit = mode === :implicit
    initialize!, advance! = implicit ? (init!, step!) : (init_empic!, step_empic!)
    st, species = setup(T, mode)
    initialize!(st, species)
    fields = implicit ? st.fields : st
    clock = T(1 / 32)
    advance!(st, species, clock)
    velocity = only(last(species).v[1])
    println((; T, mode, rho = fields.rho_np1, field = fields.E[1], velocity))
    flush(stdout)
    if mode === :legacy
        # The original metered arithmetic is part of the checkpoint policy.
        @test fields.rho_np1 == T[-2/3, 1/3, 1/3]
        @test velocity < 0
    else
        @test iszero(fields.rho_np1)
        @test all(iszero, fields.E)
        @test iszero(velocity)
    end
    mktempdir() do directory
        raw, archive = joinpath.(directory, ("charge.chk", "charge.run"))
        save_checkpoint(raw, st, species)
        archive_run(archive, st, species; rng_seed = 918)
        advance!(st, species, clock / 2)
        for (read!, file) in ((load_checkpoint!, raw), (load_archive!, archive))
            next, populations = setup(T, mode)
            read!(next, populations, file)
            advance!(next, populations, clock / 2)
            @test isequal(last(populations).v, last(species).v)
            @test isequal(last(populations).x, last(species).x)
            resumed = implicit ? next.fields : next
            @test isequal(resumed.E, fields.E)
            @test isequal(resumed.rho_np1, fields.rho_np1)
        end
    end
end

println((; VERSION, cpu = Sys.CPU_NAME, args = ARGS))
@testset "Successive partial cancellations" begin
    if ARGS == ["cost"]
        for T in (Float32, Float64), dims in ((128,), (16, 16), (8, 8, 8))
            for mode in (:pair, :warm, :cascade)
                deposit(T, dims, mode)
            end
        end
    elseif length(ARGS) == 2 && first(ARGS) in ("write", "read")
        for T in (Float32, Float64), mode in (:legacy, :stable, :permuted)
            history(T, mode, ARGS...)
        end
    else
        @assert !isempty(ARGS)
        for T in (Float32, Float64), mode in Symbol.(ARGS)
            @assert mode in (:explicit, :implicit, :legacy, :stable)
            field(T, mode)
        end
    end
    println((; peak_bytes = Int(Sys.maxrss())))
end
