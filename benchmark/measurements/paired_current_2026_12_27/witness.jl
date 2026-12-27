# First write with the parent solver. Then repeat the same trajectories
# and import both parent formats with the repaired solver.
using HybridPlasmaPIC, Serialization, Test
include("../../source_restart.jl")
const H = HybridPlasmaPIC

function initial(T, weight)
    e, i = [ParticleSet{1,T}(3; q, m = 1) for q in (-1, 1)]
    i.id .= 4:6
    e.x[1] .= i.x[1] .= 0:2
    e.v[2] .= T(3 / 4)
    st = PairedEMPICStepper(
        FourierGrid((3,), (T(3),)),
        [e, i];
        pair_rate = 2,
        pair_capacity = 1,
        pair_weight = weight,
        velocity = (0, 1, 0),
        c = 1,
    )
    st.inner.E[2] .= T(-1 / 2)
    return init!(st)
end

function sample(folder, writer, T, large)
    file = joinpath(folder, string(T, large ? "_large" : "_ordinary"))
    weight = large ? ldexp(one(T), precision(T) + 1) : one(T)
    h = T(1 / 2)
    state(st) = H._checkpoint_state(st, st.species)
    st = step!(initial(T, weight), h)
    @test st.born == 1
    @test all(iszero, st.inner.E)
    @test st.inner.J[2] == fill(T(-1), 3)
    @test all(ps -> ps.v[2][end] == 1, st.species)
    if writer
        save_checkpoint(file, st)
        archive_run(file * ".archive", st; rng_seed = 0)
    end
    before = deserialize(file)
    @test same(before, state(st))
    step!(st, h)
    @test all(iszero, st.inner.rho_np1)
    println((; T, weight, Jy = st.inner.J[2], Ey = st.inner.E[2]))
    if writer
        save_checkpoint(file * ".next", st)
    else
        @test st.inner.J[2] == fill(T(-1), 3)
        @test st.inner.E[2] == fill(h, 3)
        @test same(deserialize(file * ".next"), state(st)) == !large
        for (load!, path) in ((load_checkpoint!, file), (load_archive!, file * ".archive"))
            restored = initial(T, weight)
            load!(restored, path)
            @test same(before, state(restored))
            step!(restored, h)
            @test same(state(st), state(restored))
        end
    end
end

length(ARGS) == 2 && ARGS[1] in ("write", "read") || error("Usage: witness.jl write|read directory")
@testset "Paired midpoint current" begin
    for T in (Float32, Float64), large in (false, true)
        sample(ARGS[2], ARGS[1] == "write", T, large)
    end
end
