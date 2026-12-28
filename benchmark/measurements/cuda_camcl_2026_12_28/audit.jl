using HybridPlasmaPIC, Test
import CUDA
const X = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
@assert startswith(pathof(X), pwd())
@assert CUDA.functional() && CUDA.cuFFT.functional()
CUDA.allowscalar(false)
native(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
const snap = cuda_camcl_host_snapshot

# Independent real differentiation matrix for n=4, L=4. The odd symbol
# vanishes at k=0 and k=2, so D=(π/4)(forward_shift-backward_shift).
function der(a, d)
    delta = d == 1 ? (1, 0) : (0, 1)
    return (π / 4) .* (circshift(a, .-delta) .- circshift(a, delta))
end
curl(v) = (der(v[3], 2), -der(v[3], 1), der(v[2], 1) - der(v[1], 2))
cross(a, b) =
    ntuple(3) do i
        j, k = mod1(i + 1, 3), mod1(i + 2, 3)
        a[j] .* b[k] .- a[k] .* b[j]
    end
plus(a, b, c = 1) = map((x, y) -> x .+ c .* y, a, b)
scaled(a, c) = map(x -> x .* c, a)
difference(a, b) = maximum(map((x, y) -> maximum(abs.(x .- y)), a, b))
function force(n, u, B)
    p = n ./ 8
    J = curl(B)
    gp = (der(p, 1), der(p, 2))
    force = plus(cross(J, B), (gp..., zero(n)), -1)
    E = plus(scaled(force, inv.(n)), cross(u, B), -1)
    return (; E, J, pe = p, gradp = gp, ninv = inv.(n))
end
function orbit(v, E, B, h, last)
    if iszero(last)
        v = plus(v, plus(E, cross(v, B)), -h / 2)
    end
    half = iszero(last) ? h / 2 : (last + h) / 4
    t = scaled(B, half)
    s = scaled(t, 2 ./ (1 .+ sum(x -> x .^ 2, t)))
    minus = plus(v, E, half)
    prime = plus(minus, cross(minus, t))
    return plus(plus(minus, cross(prime, s)), E, half)
end
function cyclic(n, u, lead, lag, h, NB)
    dt = h / NB
    F(a) = scaled(curl(force(n, u, a).E), -1)
    b = plus(lag, F(lead), dt / 2)
    a = lead
    for k = 1:NB
        a = plus(a, F(b), dt)
        b = plus(b, F(a), k == NB ? dt / 2 : dt)
    end
    out = scaled(plus(a, b), 1 / 2)
    return (; lead = a, lag = b, output = out)
end
function grid(T; vacuum = false, uniform = false)
    t(i) = Float64((0, 1, 0, -1)[mod1(i, 4)])
    x = ntuple(d -> [Float64((i, j)[d] - 1) + 0.125 for i = 1:4, j = 1:4], 2)
    n = [1 + (t(i + 1) + t(j)) / 16 for i = 1:4, j = 1:4]
    v = (
        [1 / 8 + t(j + 1) / 32 for i = 1:4, j = 1:4],
        [-1 / 8 + t(i) / 32 for i = 1:4, j = 1:4],
        [(t(j) + t(i + 1)) / 32 for i = 1:4, j = 1:4],
    )
    B = (
        [1 / 4 + t(j) / 8 for i = 1:4, j = 1:4],
        [-1 / 8 + t(i + 1) / 16 for i = 1:4, j = 1:4],
        [(t(i) + t(j + 1)) / 16 for i = 1:4, j = 1:4],
    )
    if vacuum || uniform
        n .= 1
        foreach(a -> fill!(a, 0), (B..., v...))
        vacuum && (v[1][1] = 5 / 8)
    end
    host = ParticleSet{2,T}(16; q = 1, m = 1)
    linear(a) = native(T.(vec(a)))
    ps = ParticleSet{2,T}(
        map(linear, x),
        map(linear, v),
        linear(n),
        native(host.id),
        native(host.tag),
        one(T),
        one(T),
    )
    model = HybridModel(IsothermalElectrons(T(vacuum ? 0 : 1 / 8)); nfloor = 1e-6)
    st = init_camcl!(
        cuda_camcl_stepper(
            (4, 4),
            (T(4), T(4)),
            model,
            ps;
            dt = T(1 / 16),
            NB = 2,
            shape = NGP(),
            B = map(a -> native(T.(a)), B),
            particle_coordinates = T === Float32 ? :compensated : nothing,
        ),
    )
    return (; st, n, v, x, B)
end
function checkstages(T)
    (; st, n, v, x, B) = grid(T)
    tol = T === Float32 ? 4e-6 : 2e-14
    last = 0.0
    E = force(n, v, B).E
    lead = lag = B
    start = snap(st)
    @test difference(E, start.core.fields.E) < tol
    @test st.wave_limits == (T(π / 2), T(π / 2))
    values = T[]
    for (h, nb, bootstrap) in (
        (1 / 16, 2, :initial),
        (1 / 8, 4, :persistent),
        (1 / 16, 3, :substep_change),
        (1 / 16, 3, :magnetic_edit),
    )
        before = snap(st)
        if bootstrap === :magnetic_edit
            old_E = before.core.fields.E
            B = Base.setindex(B, B[3] .+ 1 / 16, 3)
            copyto!(st.fields.B[3], T.(B[3]))
            CUDA.synchronize()
            before = snap(st)
            @test isequal(old_E, before.core.fields.E)
            @test cuda_camcl_host_diagnostics(st).magnetic_edit_pending
            s = HybridPlasmaPIC._checkpoint_state(st)
            @test isequal(before, s)
            @test HybridPlasmaPIC._restore_checkpoint_state!(st, s) === st
            @test isequal(before, snap(st))
        end
        @test step_camcl!(st, zero(T); NB = 7) === st
        @test isequal(before, snap(st))
        @test step_camcl!(st, T(h); NB = nb) === st
        after = snap(st)
        @test after.receipt.bootstrap === bootstrap
        @test after.receipt.live
        @test after.receipt.sub_dt === T(h) / nb
        @test after.core.velocity_offset === T(-h / 2)
        @test after.core.time === before.core.time + T(h)
        @test after.core.step == before.core.step + 1
        carry = bootstrap === :persistent
        @test isequal(after.opening.lead, carry ? before.pair.lead : before.core.fields.B)
        @test isequal(after.opening.lag, carry ? before.pair.lag : before.core.fields.B)
        carry && @test !isequal(after.opening.lead, after.opening.lag)
        if !carry
            lead = lag = B
        end
        v = orbit(v, E, B, h, last)
        x = plus(x, v[1:2], h)
        @test after.opening.density == n
        @test difference(after.opening.velocity, v) < tol
        @test difference(after.core.species[1].v, map(vec, v)) < tol
        @test difference(after.core.species[1].x, map(vec, x)) < tol
        (; lead, lag, output) = cyclic(n, v, lead, lag, h, nb)
        B = output
        @test difference(after.pair.lead, lead) < tol
        @test difference(after.pair.lag, lag) < tol
        @test difference(after.pair.output, B) < tol
        @test isequal(after.core.fields.B, after.pair.output)
        @test after.receipt.drift == difference(after.pair.lead, after.pair.lag)
        @test after.receipt.amplitude == maximum(map(a -> maximum(abs, a), after.pair.lead))
        predictor = plus(v, plus(force(n, v, B).E, cross(v, B)), h / 2)
        f = force(n, predictor, B)
        E = f.E
        @test difference(after.core.fields.ui, predictor) < tol
        @test difference(after.core.fields.E, E) < tol
        @test difference(after.core.fields.J, f.J) < tol
        @test difference(after.core.fields.gradp, f.gradp) < tol
        @test after.core.fields.pe == f.pe
        @test maximum(abs.(after.core.fields.ninv .- f.ninv)) < tol
        push!(
            values,
            maximum((
                difference(after.core.fields.E, E),
                difference(after.core.fields.ui, predictor),
                difference(after.pair.lead, lead),
                difference(after.pair.lag, lag),
            )),
        )
        last = h
    end
    println((; T, absolute_error_each_step = values))
    baseline = HybridPlasmaPIC._checkpoint_state(st)
    for key in (:pe, :gradp, :ninv, :E, :J, :lag)
        bad = deepcopy(baseline)
        component =
            key === :lag ? bad.pair.lag[3] :
            key in (:pe, :ninv) ? bad.core.fields[key] : bad.core.fields[key][1]
        component[1] += T(1 / 64)
        @test_throws ArgumentError HybridPlasmaPIC._restore_checkpoint_state!(st, bad)
        @test isequal(snap(st), baseline)
    end
    before = copy(st.fields.B[1])
    fill!(st.fields.B[1], T(1024))
    CUDA.synchronize()
    edited = snap(st)
    @test_throws "per-particle Boris certificate" step_camcl!(st, T(1 / 16))
    @test isequal(edited, snap(st))
    copyto!(st.fields.B[1], before)
    CUDA.synchronize()
    @test isequal(baseline, snap(st))
    @test step!(st; dt = T(1 / 16), NB = 3) === st
    @test snap(st).receipt.bootstrap === :persistent
end
function rollback(T)
    st = grid(T; vacuum = true).st
    saved = snap(st)
    oldpair = st.accepted
    oldfields = st.fields
    oldmotion = st.core.motion
    oldx = only(st.species).x
    @test_throws "density/ion velocity" step_camcl!(st, one(T))
    @test isequal(saved, snap(st))
    @test st.accepted === oldpair &&
          st.fields === oldfields &&
          st.core.motion === oldmotion &&
          only(st.species).x === oldx
    @test st.receipt === nothing
    @test step_camcl!(st, T(1 / 16)) === st
    @test snap(st).receipt.bootstrap === :initial
end
function cold_bound(T)
    st = grid(T; uniform = true).st
    step_camcl!(st)
    fill!(st.fields.B[1], T(1024))
    CUDA.synchronize()
    edited = snap(st)
    @test_throws "strict frozen-mode" step_camcl!(st, T(1 / 16))
    @test isequal(edited, snap(st))
    @test st.receipt === edited.receipt
    fill!(st.fields.B[1], T(0))
    CUDA.synchronize()
    @test step_camcl!(st) === st
    @test snap(st).receipt.bootstrap === :persistent
end
function bound(T)
    n = (4, 4)
    arr(x) = native(fill(T(x), n))
    k = (T(3), T(4))
    st = (wave_limits = k, core = (work = (ninv = arr(1),),))
    # Frequencies 3*2+4*1+5*(4*1+3*2)=60. The first component of the
    # lead copy and second of the lag copy vanish.
    o = (
        lead = (arr(0), arr(-1), arr(1000)),
        lag = (arr(2), arr(0), arr(1000)),
        velocity = (arr(2), arr(-1), arr(1000)),
    )
    h = T(1 / 30)
    good = Rational{BigInt}(h) * 60 < 2 ? h : prevfloat(h)
    CUDA.synchronize()
    @test X._ccx_stability(st, o, good) === nothing
    @test_throws ArgumentError X._ccx_stability(st, o, nextfloat(good))
    # Exact endpoint for a purely advective rate 4 and for a Hall rate 4.
    axial = (wave_limits = (T(2), T(0)), core = st.core)
    blank = (arr(0), arr(0), arr(0))
    for (v, b) in (((arr(2), arr(0), arr(0)), blank), (blank, (arr(1), arr(0), arr(0))))
        sample = (velocity = v, lead = b, lag = b)
        @test X._ccx_stability(axial, sample, prevfloat(T(0.5))) === nothing
        @test_throws ArgumentError X._ccx_stability(axial, sample, T(0.5))
    end
end
@testset "CAM-CL independent field, profile, bound and rollback" for T in (Float64, Float32)
    bound(T)
    cold_bound(T)
    rollback(T)
    checkstages(T)
    flush(stdout)
end
