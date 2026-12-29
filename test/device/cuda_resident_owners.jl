module CUDAResidentOwnerTests

using HybridPlasmaPIC, Test
import CUDA

CUDA.functional() && CUDA.cuFFT.functional() ||
    error("The resident owner suite requires an NVIDIA GPU and cuFFT")
CUDA.allowscalar(false)

device(x::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(x)
function marker(x = 1.0)
    p = ParticleSet{1,Float64}(1; q = 0, m = 1)
    only(p.x)[1], p.v[1][1], p.weight[1] = x, 0.25, 0.125
    return ParticleSet{1,Float64}(
        map(device, p.x),
        map(device, p.v),
        device(p.weight),
        device(p.id),
        device(p.tag),
        p.q,
        p.m,
    )
end

@testset "Original population receives the accepted arrays in $model" for (model, build, snap) in (
    (:pec, p -> cuda_yee_pec_em_stepper((8,), (8.0,), p; dt = 1 / 8), cuda_yee_em_host_snapshot),
    (
        :yee,
        p -> init!(cuda_implicit_yee_em_stepper((8,), (8.0,), p; dt = 1 / 8)),
        cuda_implicit_yee_em_host_snapshot,
    ),
    (
        :electrostatic,
        p -> init!(cuda_implicit_electrostatic_stepper(8, 8.0, [p]; dt = 1 / 8)),
        cuda_implicit_electrostatic_host_snapshot,
    ),
    (
        :spectral,
        p -> init!(cuda_implicit_empic((7,), (7.0,), p; dt = 1 / 8)),
        cuda_implicit_em_host_snapshot,
    ),
)
    p = marker()
    st = build(p)
    opening = snap(st)
    clone = ParticleSet{1,Float64}(p.x, p.v, p.weight, p.id, p.tag, p.q, p.m)
    @test clone !== p && only(clone.x) === only(p.x)
    mktempdir() do dir
        raw, arc = joinpath(dir, "raw"), joinpath(dir, "archive")
        save_checkpoint(raw, st)
        archive_run(arc, st; rng_seed = 2)
        original = read(raw), read(arc)
        st.species[1] = clone
        @test st.owners isa Tuple && only(st.owners) === p
        @test_throws "population" step!(st; dt = 0)
        @test_throws "population" step!(st)
        if model !== :pec
            @test_throws "population" init!(st)
        end
        @test_throws "population" snap(st)
        @test_throws "population" save_checkpoint(raw, st)
        @test_throws "population" archive_run(arc, st; rng_seed = 2)
        @test_throws "population" load_checkpoint!(st, raw)
        @test_throws "population" load_archive!(st, arc)
        @test (read(raw), read(arc)) == original
        st.species[1] = p
        @test isequal(snap(st), opening)
        for (load!, file) in ((load_checkpoint!, raw), (load_archive!, arc))
            @test load!(st, file) === st
            @test isequal(snap(st), opening)
            @test step!(st) === st
            @test only(Array(only(p.x))) == 1 + 1 / 32
        end
    end
end

@testset "Implicit electrostatic inventory and private writes" begin
    a, b = marker(), marker(2.0)
    st = init!(
        cuda_implicit_electrostatic_stepper(
            8,
            8.0,
            [a, b];
            dt = 1 / 8,
            mean_electric = 0.5,
            max_iterations = 1,
        ),
    )
    snap = cuda_implicit_electrostatic_host_snapshot
    before = snap(st)
    pop!(st.species)
    @test_throws "population order" step!(st; dt = 0)
    @test_throws "population order" step!(st)
    @test_throws "population order" cuda_implicit_electrostatic_host_diagnostics(st)
    push!(st.species, b)
    @test isequal(snap(st), before)

    # Clearing the impulse must never erase the accepted electric field,
    # even when a subsequent nonlinear residual would reject the trial.
    spare = st.candidate_impulse
    st.candidate_impulse = st.fields.Ex
    @test_throws "overlap" step!(st)
    st.candidate_impulse = spare
    @test isequal(snap(st), before)
    @test step!(st) === st
    @test snap(st).fields.Ex == fill(0.5, 8)
    @test only(Array(only(b.x))) == 2 + 1 / 32
end

end
