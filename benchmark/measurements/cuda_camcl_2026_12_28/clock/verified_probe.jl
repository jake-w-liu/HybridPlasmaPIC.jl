using Test, HybridPlasmaPIC
import CUDA
using Serialization: serialize
@show VERSION Base.pkgversion(CUDA) CUDA.name(CUDA.device()) pathof(HybridPlasmaPIC)
@assert CUDA.functional() && CUDA.cuFFT.functional()
CUDA.allowscalar(false)
include(joinpath(pwd(), "benchmark/support/cuda_calls.jl"))
const HP = HybridPlasmaPIC
const CT = Base.get_extension(HP, :HybridPlasmaPICCUDAExt)
const snap = cuda_camcl_host_snapshot
function log146(args...)
    println(args...)
    flush(stdout)
end
function fixture(T, n, k; count = prod(n))
    p = ParticleSet{length(n),T}(count; q = T(k), m = T(1 + k^2))
    for i = 1:count
        I = CartesianIndices(n)[mod1(i, prod(n))]
        for d in eachindex(n)
            p.x[d][i] = T((I[d] - 1) + (k + mod(i + d, 3)) / 16)
        end
        for d = 1:3
            p.v[d][i] = T((k % 2 == 0 ? -1 : 1) * (4 + d + mod(i, 5)) / 128)
        end
        p.weight[i] = T((1 + mod(k * i + 3, 5) / 32) / (k^2))
        p.id[i] = 100k + i
        p.tag[i] = k
    end
    p
end
# The CPU endpoint predictor reuses fn and fui for the last species.
# Scatter the saved CPU half-drift coordinates with a direct tensor stencil.
function midpoint146(serial, p, n, shape)
    @assert shape isa Union{NGP,CIC} && serial.g.L == n
    D = length(n)
    density = zeros(Float64, n)
    current = ntuple(_ -> zeros(Float64, n), 3)
    j = 0
    for row in p, i in eachindex(row.weight)
        j += 1
        x = map(a -> Float64(a[j]), serial.xmid)
        base = map(z -> floor(Int, z + (shape isa NGP ? 0.5 : 0)), x)
        for shift in CartesianIndices(ntuple(_ -> shape isa NGP ? 1 : 2, D))
            node = ntuple(d -> mod1(base[d] + shift[d], n[d]), D)
            stencil = shape isa NGP ? 1.0 : prod(d -> 1 - abs(x[d] - (base[d] + shift[d] - 1)), 1:D)
            amount = Float64(row.weight[i]) * Float64(row.q) * stencil
            density[node...] += amount
            for k = 1:3
                current[k][node...] += amount * Float64(row.v[k][i])
            end
        end
    end
    return density, map(a -> a ./ density, current)
end
function coupled(T, n, shape; scaled = true)
    D = length(n)
    L = map(T, n)
    v = PolytropicElectrons(T(0.25), T(1.25), scaled ? T(5 / 3) : T(2))
    model = HybridModel(v; nfloor = T(1 / 16))
    policy = scaled ? :scaled : nothing
    p = [fixture(T, n, k; count = k == 3 ? 0 : prod(n)) for k = 1:3]
    h = T(1 / 64)
    Bs = ntuple(3) do c
        d = mod1(c + 1, D)
        [
            T((c == 2 ? 1 / 2 : 1 / 16) + sinpi(2 * (I[d] - 1) / n[d]) / 32) for
            I in CartesianIndices(n)
        ]
    end
    function make(count = -1)
        rows = count < 0 ? p : [fixture(T, n, k; count = count + k - 1) for k = 1:3]
        cuda_camcl_stepper(
            n,
            L,
            model,
            map(device, rows);
            dt = h,
            NB = 4,
            B = map(device, Bs),
            shape,
            polytropic_power = policy,
            particle_coordinates = T === Float32 ? :compensated : nothing,
        )
    end
    st = make()
    dst = make(0)
    @test_throws ArgumentError step_camcl!(st)
    @test init!(st) === st
    serial = CAMCLStepper(FourierGrid(n, L), model, shape, 0)
    foreach(copyto!, serial.fields.B, Bs)
    init_camcl!(serial, p)
    atol = T === Float32 ? 64eps(T) : 2e-10
    gap(a, b) = maximum(abs, a .- b; init = zero(T))
    function compare()
        s = snap(st)
        @test (s.core.time, s.core.step) == (serial.time[], serial.step[])
        peak = 0.0
        for (a, b) in zip(s.core.species, p)
            for (x, y) in zip((a.v..., a.x...), (b.v..., b.x...))
                peak = max(peak, gap(x, y))
                @test gap(x, y) <= atol
            end
            @test (a.weight, a.id, a.tag) == (b.weight, b.id, b.tag)
        end
        for k in (:B, :E, :J, :ui, :gradp)
            for (a, b) in zip(getproperty(s.core.fields, k), getproperty(serial.fields, k))
                peak = max(peak, gap(a, b))
                @test gap(a, b) <= atol
            end
        end
        for k in (:n, :pe, :ninv)
            a = getproperty(s.core.fields, k)
            b = getproperty(serial.fields, k)
            peak = max(peak, gap(a, b))
            @test gap(a, b) <= atol
        end
        if s.receipt !== nothing
            @test s.receipt.live == serial.cl_live[]
            @test s.receipt.sub_dt == serial.cl_h[]
            midpoint_n, midpoint_u = midpoint146(serial, p, n, shape)
            for (a, b) in zip(
                (
                    s.opening.density,
                    s.opening.velocity...,
                    s.pair.lead...,
                    s.pair.lag...,
                    s.pair.output...,
                ),
                (midpoint_n, midpoint_u..., serial.Blead..., serial.Blag..., serial.Bout...),
            )
                peak = max(peak, gap(a, b))
                @test gap(a, b) <= atol
            end
            @test maximum(gap.(s.pair.lead, s.pair.lag)) == s.receipt.drift
            @test maximum(maximum(abs, a) for a in s.pair.lead) == s.receipt.amplitude
        end
        for i = 1:prod(n)
            predicted =
                T(BigFloat(v.pe0) * (BigFloat(s.core.fields.n[i]) / BigFloat(v.n0))^BigFloat(v.γ))
            @test abs(s.core.fields.pe[i] - predicted) <= 2eps(predicted)
        end
        log146((; T, n, shape, k = s.core.step, peak, receipt = s.receipt))
        s
    end
    s = compare()
    function roundtrip(s)
        d = HP._checkpoint_state(st)
        @test isequal(d, s)
        @test HP._restore_checkpoint_state!(dst, d) === dst
        @test isequal(snap(dst), s)
        @test step_camcl!(dst, zero(T)) === dst
        @test isequal(snap(dst), s)
        for key in (:pe, :ninv, :E, :J, :gradp)
            bad = deepcopy(d)
            a = getproperty(bad.core.fields, key)
            a = a isa Tuple ? last(a) : a
            a[end] = nextfloat(a[end])
            @test_throws ArgumentError HP._restore_checkpoint_state!(dst, bad)
            @test isequal(snap(dst), s)
        end
        bad = deepcopy(d)
        bad.core.species[1].weight[end] += T(0.25)
        @test_throws ArgumentError HP._restore_checkpoint_state!(dst, bad)
        @test isequal(snap(dst), s)
        if !s.core.primed
            bad = deepcopy(d)
            bad.core.species[2].v[1][1] += T(0.25)
            @test_throws ArgumentError HP._restore_checkpoint_state!(dst, bad)
            @test isequal(snap(dst), s)
        else
            bad = deepcopy(d)
            bad.opening.velocity[1][end] += T(0.25)
            @test_throws ArgumentError HP._restore_checkpoint_state!(dst, bad)
            @test isequal(snap(dst), s)
        end
        if haskey(s.core, :offsets)
            bad = deepcopy(d)
            bad.core.offsets[1][1][end] = 1.0
            @test_throws ArgumentError HP._restore_checkpoint_state!(dst, bad)
            @test isequal(snap(dst), s)
        end
        @test !st.busy[] && !dst.busy[] && !dst.core.busy[] && !st.core.busy[]
    end
    roundtrip(s)
    for (k, (dt, nb, reason)) in enumerate((
        (h, 4, :initial),
        (h / 2, 2, :persistent),
        (h, 2, :substep_change),
        (h, 2, :magnetic_edit),
    ))
        if k == 4
            # Edit one component only in the last memory plane.
            edit = copy(s.core.fields.B[3])
            edit[end] += T(1 / 16)
            copyto!(serial.fields.B[3], edit)
            copyto!(st.fields.B[3], edit)
            s = snap(st)
            @test cuda_camcl_host_diagnostics(st).magnetic_edit_pending
            roundtrip(s)
        end
        previous = s
        step_camcl!(st, dt; NB = nb)
        step_camcl!(serial, p, dt; NB = nb)
        s = compare()
        @test s.receipt.bootstrap === reason
        @test s.receipt.drift > 0
        @test s.opening.lead ==
              (reason === :persistent ? previous.pair.lead : previous.core.fields.B)
        @test s.opening.lag == (reason === :persistent ? previous.pair.lag : previous.core.fields.B)
        if k == 2
            roundtrip(s)
            for bad in (NaN, Inf, -1, 128.0, 2 * floatmin(T))
                @test_throws ArgumentError step_camcl!(st, bad; NB = 2)
                @test isequal(s, snap(st))
            end
            work = st.candidate
            st.candidate = st.accepted
            @test_throws ArgumentError step_camcl!(st)
            st.candidate = work
            @test isequal(s, snap(st))
        end
        if k == 4
            step_camcl!(dst, dt; NB = nb)
            b = snap(dst)
            @test b.receipt.bootstrap === :magnetic_edit
            @test maximum(gap.(s.pair.output, b.pair.output)) <= atol
            @test maximum(gap.(s.core.fields.E, b.core.fields.E)) <= atol
        end
    end
    @test all(a -> a isa CUDA.CuArray{T,D,CUDA.DeviceMemory}, CT._ccx_extra(st))
    @test length(st.core.work.rates) == 1
    @test length(CT._ccx_extra(st)) == 40
    @test cuda_camcl_host_diagnostics(st).represented_electron_internal_exact > 0
    before = HP._checkpoint_state(st)
    @test init_camcl!(st) === st
    @test snap(st).receipt === nothing
    @test snap(st).core.time === zero(T)
    @test HP._restore_checkpoint_state!(st, before) === st
    @test isequal(snap(st), before)
    CUDA.synchronize()
    source = () -> step_camcl!(st)
    source()
    r = CUDA.@timed source()
    t = transfers(source)
    log146((; T, n, r.time, r.cpu_bytes, r.gpu_bytes, t))
    @test t.uploaded == 0 && t.downloaded > 0 && t.internal > 0
end
function mode(T)
    n = (2, 4)
    L = (T(2), T(2pi))
    p = ParticleSet{2,T}(prod(n); q = 1, m = T(2^50))
    for i = 1:prod(n)
        I = CartesianIndices(n)[i]
        p.x[1][i] = T(I[1] - 0.8)
        p.x[2][i] = T((I[2] - 0.8) * L[2] / 4)
        p.weight[i] = L[2] / 4
        p.id[i] = i
    end
    q = [cispi((I[2] - 1) / 2) for I in CartesianIndices(n)]
    B = (T.(real.(q) / 2), ones(T, n), T.(-imag.(q) / 2))
    model = HybridModel(IsothermalElectrons(zero(T)))
    make() = init_camcl!(
        cuda_camcl_stepper(
            n,
            L,
            model,
            device(p);
            dt = T(2),
            NB = 2,
            B = map(device, B),
            shape = NGP(),
        ),
    )
    trial = make()
    @test trial.wave_limits == (zero(T), one(T))
    s0 = snap(trial)
    @test_throws ArgumentError step_camcl!(trial, T(4))
    @test isequal(s0, snap(trial))
    step_camcl!(trial)
    s = HP._checkpoint_state(trial)
    log146((; T, mode = s.receipt))
    c(B) = B[1] .- im .* B[3]
    @test maximum(abs, c(s.pair.lead) .- (-0.25 + 0.5im) .* q) <= 64eps(T)
    @test maximum(abs, c(s.pair.lag) .- (-0.25 + 0.375im) .* q) <= 64eps(T)
    @test !s.receipt.live
    @test abs(s.receipt.drift - T(1 / 8)) <= 64eps(T)
    @test HP._restore_checkpoint_state!(trial, s) === trial
    step_camcl!(trial)
    t = snap(trial)
    @test t.receipt.bootstrap === :copy_drift
    @test t.opening.lead == t.opening.lag == s.pair.output
    bad = (;
        t...,
        receipt = (; t.receipt..., bootstrap = :persistent),
        opening = (; t.opening..., lead = deepcopy(s.pair.lead), lag = deepcopy(s.pair.lag)),
    )
    @test_throws ArgumentError HP._restore_checkpoint_state!(trial, bad)
    @test isequal(t, snap(trial))
    near = make()
    @test step_camcl!(near, prevfloat(T(4))) === near
    return true
end
include("edge.jl")
@testset "audit146" begin
    @testset "Mode $T" for T in (Float64, Float32)
        @test mode(T)
    end
    @testset "Coupled $T" for (T, n, shape, scaled) in
                              ((Float32, (5, 4), NGP(), true), (Float64, (4, 3, 3), CIC(), false))
        coupled(T, n, shape; scaled)
    end
end
