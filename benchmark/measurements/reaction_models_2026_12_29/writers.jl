using HybridPlasmaPIC, Test
const fixture = only(ARGS)
Base.include_string(@__MODULE__, first(split(read(fixture, String), "function contrast(")), fixture)
function preserve(T, mode, dir)
    make() = uniform(mode, T, 430, dir)
    src = make()
    st, s = src
    for h in T[1/32, 1/32, 1/4]
        step!(src..., h)
    end
    clean = signature(src...)
    before, after = if mode == :cells
        gas = st.neutral_streams.reservoir
        gas.transport.opening, gas.phase.opening
    else
        gas = st.thermal_bath
        gas.transport.before, gas.remaining
    end
    firstfour = 1:4
    earlier, later = before[firstfour], after[firstfour]
    mktempdir() do temp
        raw, arc = joinpath(temp, "previous"), joinpath(temp, "wrapped")
        save_checkpoint(raw, src...)
        archive_run(arc, src...; rng_seed = 430)
        before[firstfour] = earlier[[2, 1, 4, 3]]
        rejected = circshift(before[firstfour], dir)
        after[firstfour] =
            mode == :cells ? deepcopy(rejected) :
            [H._ionizing_es_cell_maxwell_state(T, row) for row in rejected]
        for (file, writer) in (
            (raw, () -> save_checkpoint(raw, src...)),
            (arc, () -> archive_run(arc, src...; rng_seed = 430)),
        )
            bytes = read(file)
            @test_throws "cold cell drift" writer()
            @test bytes == read(file)
            @test !st.busy[]
        end
        before[firstfour], after[firstfour] = earlier, later
        @test isequal(clean, signature(src...))
        step!(src..., T(1 / 4))
        @test (st.total.events, st.nextid) == (dir < 0 ? (0, 3) : (1, 5))
        for (file, loader) in ((raw, load_checkpoint!), (arc, load_archive!))
            dest = make()
            loader(dest..., file)
            @test isequal(clean, signature(dest...))
            step!(dest..., T(1 / 4))
            @test isequal(signature(src...), signature(dest...))
        end
        println((; T, mode, dir, preserved = 2, events = st.total.events, nextid = st.nextid))
        flush(stdout)
    end
end
@testset "Refuse reversed drift before replacing valid files" begin
    for T in (Float32, Float64), mode in (:cells, :moments), dir in (-1, 1)
        preserve(T, mode, dir)
    end
end

# Exercise the concrete checkpoint path across both branches of the
# clock-uncertainty test. The motion itself carries optional bounds.
function late_cell(g, velocity, n, w, y, elapsed, uncertainty, moments)
    motion = H._ionizing_es_cold_motion(g, velocity, elapsed, uncertainty, n)
    return H._ionizing_es_check_cold_mixing(g.n, velocity, n, w, y; moments, motion...)
end
function infer_cells(T, ::Val{D}) where {D}
    g = FourierGrid(ntuple(_ -> 4, Val(D)), ntuple(_ -> one(T), Val(D)))
    v = ntuple(i -> i <= D ? T((-1)^i) : zero(T), Val(3))
    step = ntuple(i -> Q((-1)^i // 8), Val(D))
    w = Q[1 + (i % 5) for i = 1:prod(g.n)]
    remap(x) = H._ionizing_es_translate_cells(x, g.n, step)
    y = remap(remap(w))
    x, z = reshape(w, g.n), reshape(y, g.n)
    power = H._ionizing_es_cold_power(z)
    observed = @inferred H._ionizing_es_cold_stats(x, power)
    @test observed == (minimum(w), maximum(w), sum(w))
    precise = H._ionizing_es_cold_motion(g, v, Q(1 // 16), Q(0), 2)
    @test precise.drift !== nothing && precise.shift !== nothing
    @test (@inferred H._ionizing_es_check_cold_drift(x, z, precise.drift, power, Q(0), Q(4))) ===
          nothing
    imprecise = H._ionizing_es_cold_motion(g, v, Q(1), Q(1 // 4), 4)
    @test imprecise.drift === nothing && imprecise.shift === nothing
    for moments in (true, false)
        @test (@inferred late_cell(g, v, 2, w, y, Q(1 // 16), Q(0), moments)) === nothing
        @test (@inferred late_cell(g, v, 4, w, w, Q(1), Q(1 // 4), moments)) === nothing
    end
end
@testset "Concrete cell statistics and validation" begin
    for T in (Float32, Float64), D = 1:3
        infer_cells(T, Val(D))
    end
end
