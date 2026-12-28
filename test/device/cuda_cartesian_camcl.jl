using HybridPlasmaPIC, Test
using Serialization: serialize
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("NVIDIA GPU and cuFFT required")
CUDA.allowscalar(false)

resident(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
function parallel_ions(n, T; empty = false)
    D = length(n)
    p = ParticleSet{D,T}(empty ? 0 : prod(n); q = 1, m = 1)
    if !empty
        for i in eachindex(p.weight)
            I = CartesianIndices(n)[i]
            for d = 1:D
                p.x[d][i] = T(I[d] - 1)
            end
            p.v[1][i] = T(1 / 4)
            p.weight[i] = one(T)
            p.id[i] = i
        end
    end
    return ParticleSet{D,T}(
        map(resident, p.x),
        map(resident, p.v),
        resident(p.weight),
        resident(p.id),
        resident(p.tag),
        p.q,
        p.m,
    )
end
function launch(n, T, shape; empty = false)
    ions = parallel_ions(n, T; empty)
    B = map(resident, (ones(T, n), zeros(T, n), zeros(T, n)))
    closure =
        length(n) == 2 ? PolytropicElectrons(T(1 / 8), one(T), T(2)) : IsothermalElectrons(T(1 / 8))
    model = HybridModel(closure; nfloor = T(1e-5))
    return cuda_camcl_stepper(
        n,
        T.(n),
        model,
        [ions];
        dt = T(1 / 32),
        NB = 4,
        shape,
        B,
        cartesian = true,
        particle_coordinates = T === Float32 ? :compensated : nothing,
    )
end
const snap = cuda_camcl_host_snapshot

@testset "Persistent copies and current, D$D $T $shape" for (D, shape) in (
        (1, CIC()),
        (2, TSC()),
        (3, NGP()),
        (3, PCS()),
    ),
    T in (Float32, Float64)

    n = ntuple(d -> 6 - d, D)
    h = T(1 / 32)
    st = init_camcl!(launch(n, T, shape))
    initial = snap(st)
    @test initial.receipt === initial.opening === nothing
    @test initial.pair.lead == initial.pair.lag == initial.pair.output == initial.core.fields.B
    @test step!(st; dt = zero(T)) === st
    @test isequal(snap(st), initial)
    @test step_camcl!(st) === st
    @test snap(st).receipt.bootstrap === :initial
    step_camcl!(st, h / 2; NB = 2)
    s = snap(st)
    @test s.receipt.bootstrap === :persistent
    @test s.receipt.sub_dt === h / 4
    @test s.receipt.live && s.receipt.subcycles == 2
    @test s.core.velocity_offset === -h / 4
    @test s.core.time === 3h / 2 && s.core.step === 2
    @test isequal(s.pair.output, s.core.fields.B)
    @test all(
        a -> a isa CUDA.CuArray,
        (st.fields.B..., st.accepted.pair.lead..., st.accepted.pair.lag...),
    )
    m = cuda_camcl_host_diagnostics(st)
    @test m.cyclic == s.receipt
    @test abs(Float64(m.midpoint.charge_exact) / prod(n) - 1) <= 32eps(T)
    @test abs(Float64(m.midpoint.ion_current_exact[1]) / prod(n) - 1 / 4) <= 32eps(T)
    @test m.divergence_max <= 128eps(T)
    @test maximum(abs, only(s.core.species).x[1] .- only(initial.core.species).x[1] .- 3h / 8) <=
          64eps(T)
    @test all(
        d -> maximum(abs, only(s.core.species).v[d] .- only(initial.core.species).v[d]) <= 64eps(T),
        1:3,
    )
    @test_throws ArgumentError step_camcl!(st, h; NB = 1)
    @test_throws ArgumentError step_camcl!(st, T(8); NB = 2)
    @test isequal(snap(st), s)
    step!(st; dt = h, NB = 2)
    @test snap(st).receipt.bootstrap === :substep_change
    fill!(st.fields.B[1], T(2))
    pending = snap(st)
    @test cuda_camcl_host_diagnostics(st).magnetic_edit_pending
    mktempdir() do dir
        raw, arc = joinpath(dir, "raw"), joinpath(dir, "archive")
        save_checkpoint(raw, st)
        archive_run(arc, st; rng_seed = 7)
        original = read(arc)
        branch = launch(n, T, shape; empty = true)
        @test load_checkpoint!(branch, raw) === branch
        @test isequal(snap(branch), pending)
        @test load_archive!(branch, arc) === branch
        @test isequal(snap(branch), pending)
        for bad in (
            (; pending..., schema = 0),
            (; pending..., receipt = (; pending.receipt..., subcycles = 1)),
            (; pending..., receipt = (; pending.receipt..., drift = T(5))),
            (; pending..., opening = (; pending.opening..., density = pending.core.fields.n)),
        )
            serialize(raw, bad)
            @test_throws ArgumentError load_checkpoint!(branch, raw)
            @test isequal(snap(branch), pending)
        end
        bad = deepcopy(pending)
        bad.pair.output[2][1] += T(1 / 4)
        serialize(raw, bad)
        @test_throws ArgumentError load_checkpoint!(branch, raw)
        @test isequal(snap(branch), pending)
        archived = copy(branch.accepted.pair.lead[2])
        fill!(branch.accepted.pair.lead[2], one(T))
        @test_throws ArgumentError archive_run(arc, branch; rng_seed = 7)
        @test read(arc) == original
        copyto!(branch.accepted.pair.lead[2], archived)
        for model in (branch, st)
            step!(model; dt = h, NB = 2)
            @test snap(model).receipt.bootstrap === :magnetic_edit
        end
        @test isequal(snap(branch), snap(st))
    end
end
