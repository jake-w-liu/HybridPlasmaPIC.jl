using HybridPlasmaPIC, Test
using Serialization: serialize
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("physical NVIDIA device and cuFFT required")
CUDA.allowscalar(false)

resident(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
resident(p::ParticleSet{D,T}) where {D,T} = ParticleSet{D,T}(
    map(resident, p.x),
    map(resident, p.v),
    resident(p.weight),
    resident(p.id),
    resident(p.tag),
    p.q,
    p.m,
)
snapshot(st) = cuda_implicit_em_host_snapshot(st)

function lattice(n::NTuple{D}, T; fixed = false, empty = false) where {D}
    ps = ParticleSet{D,T}(empty ? 0 : prod(n); q = fixed ? 1 : -1, m = 1)
    for i in eachindex(ps.weight)
        ps.weight[i] = 1
        ps.v[2][i] = fixed ? -3 : T(1 / 8)
        ps.id[i] = i + (fixed ? prod(n) : 0)
        ps.tag[i] = 3
        for d = 1:D
            ps.x[d][i] = CartesianIndices(n)[i][d] - 1
        end
    end
    return ps
end
function homogeneous(n, T, shape; fixed = false, empty = false, kwargs...)
    rows = [resident(lattice(n, T; empty))]
    fixed && push!(rows, resident(lattice(n, T; fixed, empty)))
    cuda_implicit_empic(
        n,
        T.(n),
        rows;
        dt = T(1 / 8),
        c = 2,
        shape,
        mobile = fixed ? (true, false) : (true,),
        background_charge = fixed ? 0 : 1,
        kwargs...,
    )
end

# A uniform transverse drift excites just the spatial mean. The two
# components of that oscillator undergo the midpoint Cayley rotation.
function oscillator(n, T, shape)
    st = homogeneous(n, T, shape)
    @test st isa CUDAImplicitEMPICStepper
    @test_throws ArgumentError step!(st)
    @test init!(st) === st
    @test cuda_implicit_em_host_diagnostics(st).defects === nothing
    for j = 1:3
        @test step!(st) === st
        a = snapshot(st)
        phase = 2j * atan(1 / 16)
        @test a.step == j && a.time == j / 8
        @test maximum(abs, a.fields.E[2] .- sin(phase) / 8) < 100eps(T)
        @test maximum(abs, only(a.species).v[2] .- cos(phase) / 8) < 100eps(T)
        @test maximum(abs, a.fields.rho) <= 32eps(T)
        @test maximum(x -> maximum(abs, x), a.fields.B) <= 32eps(T)
        if length(n) == 1 && shape isa CIC
            @test all(
                x -> all(iszero, x),
                (a.fields.B..., a.fields.E[1], a.fields.E[3], only(a.species).v[1]),
            )
        end
        d = cuda_implicit_em_host_diagnostics(st)
        r = d.latest
        @test r === st.latest
        @test 1 < r.iterations <= 40
        @test max(r.velocity, r.ampere, r.faraday) <= 64eps(T)
        @test max(r.gauss, r.magnetic_divergence, r.continuity) <= 256eps(T)
        @test sum(d.defects) == r.work[1] + r.work[5]
        @test maximum(abs, d.defects) <= prod(n) * 8eps(T)
        @test step!(st; dt = 0) === st
        @test isequal(a, snapshot(st))
    end
end

# An undamped solve satisfied the absolute velocity gate at every
# update, but drifted beyond 100 eps after twenty steps.
function uniform_response(T)
    st = init!(homogeneous((9, 9, 9), T, CIC()))
    for i = 1:20
        step!(st)
        @test st.latest.iterations == 2
        @test st.latest.velocity <= 64eps(T)
    end
    a = snapshot(st)
    phase = 40atan(1 / 16)
    @test maximum(abs, a.fields.E[2] .- sin(phase) / 8) < 100eps(T)
    @test maximum(abs, only(a.species).v[2] .- cos(phase) / 8) < 100eps(T)
end

# The mean oscillator has the same frequency when one mobile population
# is split, when the neutralizer is fixed, and when both signs can move.
function coupled_response(T)
    n = (5,)
    for (q, m, w, u, mobile, bg) in (
        (-1, 1, (1 / 4, 3 / 4), (1 / 8, 1 / 8), true, 1),
        (1, 1, (1, 1), (1 / 8, -3), false, 0),
        (2, 2, (1 / 2, 1 / 4), (9 / 8, 7 / 8), true, 0),
        (1, 2, (1 / 2, 1), (1 / 8, -1 / 16), true, -1 / 2),
    )
        a, b = lattice(n, T), lattice(n, T; fixed = true)
        b.q, b.m = T(q), T(m)
        for i = 1:2
            fill!((a, b)[i].weight, T(w[i]))
            fill!((a, b)[i].v[2], T(u[i]))
        end
        st = init!(
            cuda_implicit_empic(
                n,
                T.(n),
                [resident(a), resident(b)];
                dt = 1 / 8,
                mobile = (true, mobile),
                background_charge = bg,
            ),
        )
        for step = 1:20
            step!(st)
            @test st.latest.iterations == 2
        end
        s = snapshot(st)
        phase = 40atan(1 / 16)
        @test maximum(abs, s.fields.E[2] .- sin(phase) / 8) < 100eps(T)
        for i = 1:2
            qm = i == 1 ? -1 : (mobile ? q / m : 0)
            v = u[i] + qm * (1 - cos(phase)) / 8
            @test maximum(abs, s.species[i].v[2] .- v) < 100eps(T)
        end
    end
end

function restart(n, T)
    mktempdir() do dir
        raw = joinpath(dir, "raw")
        arc = joinpath(dir, "archive")
        st = init!(homogeneous(n, T, CIC(); fixed = true))
        initial = snapshot(st)
        for j = 0:2
            a = snapshot(st)
            @test a.schema === 4
            @test a.spectral_mean === :single_round
            @test isequal(a.species[2], initial.species[2])
            save_checkpoint(raw, st)
            archive_run(arc, st; rng_seed = 17)
            @test load_archive(arc).meta.backend == "CUDA"
            step!(st)
            continued = snapshot(st)
            for (restore!, path) in ((load_checkpoint!, raw), (load_archive!, arc))
                target = homogeneous(n, T, CIC(); fixed = true, empty = true)
                @test restore!(target, path) === target
                @test isequal(snapshot(target), a)
                step!(target)
                @test isequal(snapshot(target), continued)
            end
            j == 0 && continue
            for bad in (
                (; a..., time = nextfloat(a.time)),
                (; a..., schema = 1),
                (; a..., schema = 2),
                (; a..., spectral_mean = :rounded_sum),
                (; a..., schema = 3),
                (; a..., relaxation = prevfloat(a.relaxation)),
                (; a..., relaxation = Float32(a.relaxation)),
                (; a..., latest = (; a.latest..., iterations = a.latest.iterations + 1)),
                (; a..., latest = (; a.latest..., work = reverse(a.latest.work))),
            )
                serialize(raw, bad)
                @test_throws ArgumentError load_checkpoint!(st, raw)
                @test isequal(snapshot(st), continued)
            end
            for edit! in (
                b -> b.fields.B[2][1] += 1 / 8,
                b -> b.fields.E[2][1] += 1 / 8,
                b -> b.fields.J[1][1] += 1 / 8,
                b -> b.fields.Jraw[2][1] += 1 / 8,
                b -> b.opening.fields.rho[1] += 1 / 8,
                b -> b.opening.species[1].v[2][1] += 1 / 8,
                b -> b.species[1].x[1][1] += 1 / 8,
                b -> b.species[1].id[1] += 7,
            )
                b = deepcopy(a)
                edit!(b)
                serialize(raw, b)
                @test_throws ArgumentError load_checkpoint!(st, raw)
                @test isequal(snapshot(st), continued)
            end
            let b = deepcopy(a)
                b.offsets[1][1][1] = 0.25
                serialize(raw, b)
                @test_throws ArgumentError load_checkpoint!(st, raw)
                @test isequal(snapshot(st), continued)
            end
        end
        fill!(st.fields.J[2], T(2))
        @test_throws ArgumentError save_checkpoint(raw, st)
        @test_throws ArgumentError archive_run(arc, st; rng_seed = 17)
    end
end

function opening_constraints(T)
    n = (3,)
    ps = resident(lattice(n, T; empty = true))
    st = init!(cuda_implicit_empic(n, (T(3 / 64),), ps; dt = T(1 / 8)))
    initial = snapshot(st)
    for current in (st.fields.J[1], st.fields.Jraw[1])
        fill!(current, one(T))
        @test_throws ArgumentError step!(st)
        fill!(current, zero(T))
        @test isequal(snapshot(st), initial)
    end
    step!(st)
    before = snapshot(st)
    # The projection removes [0,a,-a]. Its update is within tolerance,
    # but max |∂x| = 2 k a / √3 violates the opening constraint.
    a = 32eps(T)
    @test a < st.configuration.nonlinear_atol
    @test 2a * (2π / only(st.g.L)) / sqrt(3) > st.configuration.constraint_atol
    k = Array(st.g.k[1])
    fill!(st.g.k[1], zero(T))
    @test_throws ArgumentError step!(st)
    @test_throws ArgumentError cuda_implicit_em_host_diagnostics(st)
    copyto!(st.g.k[1], k)
    @test isequal(snapshot(st), before)
    for field in (:E, :B, :J, :Jraw)
        leaf = getproperty(st.fields, field)[1]
        copyto!(leaf, field in (:E, :B) ? T[0, a, -a] : fill(T(NaN), 3))
        @test_throws ArgumentError step!(st; dt = 0)
        @test_throws ArgumentError cuda_implicit_em_host_diagnostics(st)
        @test_throws ArgumentError snapshot(st)
        @test_throws ArgumentError step!(st)
        copyto!(leaf, getproperty(before.fields, field)[1])
        @test isequal(snapshot(st), before)
    end
    # This edit keeps both divergences zero and violates Ampère.
    fill!(st.fields.J[2], one(T))
    @test_throws ArgumentError step!(st)
    fill!(st.fields.J[2], zero(T))
    @test isequal(snapshot(st), before)
    mktempdir() do dir
        path = joinpath(dir, "accepted")
        save_checkpoint(path, st)
        continued = snapshot(step!(st))
        load_checkpoint!(st, path)
        @test isequal(snapshot(st), before)
        @test isequal(snapshot(step!(st)), continued)
    end
end

function inventory_binding(T)
    # Neither the force nor the charge can expose an edit to this tracer.
    p = resident(ParticleSet{1,T}(1; q = 0, m = 1))
    st = init!(cuda_implicit_empic((3,), (T(3),), p; dt = T(1 / 8)))
    start = snapshot(st)
    accepted = snapshot(step!(st))
    @test isequal(start.species, accepted.opening.species)
    mktempdir() do dir
        raw = joinpath(dir, "raw")
        arc = joinpath(dir, "archive")
        save_checkpoint(raw, st)
        archive_run(arc, st; rng_seed = 17)
        # Equal values still require distinct arrays within the endpoint
        # and across the two sides of the recorded interval.
        meta = load_archive(arc).meta
        for bad in (
            (; accepted..., fields = (; accepted.fields..., J = accepted.fields.Jraw)),
            (; accepted..., opening = (; accepted.opening..., offsets = accepted.offsets)),
        )
            @test isequal(bad, accepted)
            serialize(raw, bad)
            save_run(arc, bad, meta)
            @test_throws ArgumentError load_checkpoint!(st, raw)
            @test_throws ArgumentError load_archive!(st, arc)
            @test isequal(snapshot(st), accepted)
        end
        save_checkpoint(raw, st)
        archive_run(arc, st; rng_seed = 17)
        for field in (:weight, :id, :tag)
            a = getproperty(p, field)
            fill!(a, eltype(a)(17))
            @test_throws ArgumentError step!(st; dt = 0)
            @test_throws ArgumentError step!(st)
            @test_throws ArgumentError cuda_implicit_em_host_diagnostics(st)
            @test_throws ArgumentError snapshot(st)
            @test_throws ArgumentError save_checkpoint(raw, st)
            @test_throws ArgumentError archive_run(arc, st; rng_seed = 17)
            @test load_checkpoint!(st, raw) === st
            @test isequal(snapshot(st), accepted)
            @test load_archive!(st, arc) === st
            @test isequal(snapshot(st), accepted)
        end
        fill!(p.id, UInt64(17))
        init!(st)
        @test only(snapshot(st).species).id == UInt64[17]
        @test only(snapshot(step!(st)).opening.species).id == UInt64[17]
        save_checkpoint(raw, st)
    end
end

function rejection(T)
    n = (5,)
    L = T.(n)
    host = lattice(n, T)
    ps = resident(host)
    @test_throws ArgumentError cuda_implicit_empic(n, L, host; dt = 1)
    @test_throws ArgumentError cuda_implicit_empic(n, L, ps; dt = 0)
    @test_throws ArgumentError cuda_implicit_empic(n, L, ps; dt = 1, mobile = (1,))
    @test_throws ArgumentError cuda_implicit_empic(n, L, ps; dt = 1, shape = NGP())
    @test_throws ArgumentError cuda_implicit_empic((4,), L, ps; dt = 1)
    @test_throws ArgumentError cuda_implicit_empic(n, L, [ps, ps]; dt = 1)
    unbalanced = cuda_implicit_empic(n, L, ps; dt = 1)
    @test_throws ArgumentError init!(unbalanced)
    @test !unbalanced.initialized
    E = ntuple(_ -> resident(fill(T(1 / 4), n)), 3)
    st = init!(homogeneous(n, T, CIC(); max_iterations = 1, E))
    a = snapshot(st)
    @test_throws ArgumentError step!(st)
    @test isequal(snapshot(st), a)
    @test_throws ArgumentError step!(st; dt = st.dt * 2)
    st.busy[] = true
    @test_throws ArgumentError step!(st)
    st.busy[] = false
    p = only(st.species)
    p.v = reverse(p.v)
    @test_throws ArgumentError step!(st)
    p.v = reverse(p.v)
    @test isequal(snapshot(st), a)
    vacuum = init!(cuda_implicit_empic(n, L, resident(lattice(n, T; empty = true)); dt = T(1 / 8)))
    step!(vacuum)
    @test iszero(sum(abs, vacuum.latest.work))

    # The full path ends at floatmin, but its midpoint is subnormal.
    # A later scatter must not clear this first status word.
    marker = ParticleSet{1,T}(1; q = 0, m = 1)
    marker.weight[1] = one(T)
    marker.v[1][1] = 4floatmin(T)
    rejected = init!(cuda_implicit_empic(n, L, resident(marker); dt = T(1 / 4)))
    before = snapshot(rejected)
    for _ = 1:2
        @test_throws "category 4" step!(rejected)
        @test isequal(snapshot(rejected), before)
    end
end

# On this constant mode the Fourier derivatives vanish exactly. A tracer
# should resolve a full ulp of electric impulse, and a quarter-ulp impulse
# cannot satisfy the endpoint equation at zero tolerance.
function endpoint_residuals(T)
    n = (3,)
    seed(value) = ntuple(d -> resident(fill(d == 2 ? T(value) : zero(T), n)), 3)
    p = lattice(n, T)
    p.q = one(T)
    fill!(p.v[2], one(T))
    fill!(p.weight, zero(T))
    for impulse in (eps(T), eps(T) / 4), guide in (zero(T), one(T))
        st = init!(
            cuda_implicit_empic(
                n,
                T.(n),
                resident(p);
                dt = one(T),
                E = seed(impulse),
                B = seed(guide),
                nonlinear_atol = zero(T),
                max_iterations = 3,
            ),
        )
        if impulse == eps(T)
            step!(st)
            @test all(==(nextfloat(one(T))), only(snapshot(st).species).v[2])
            @test iszero(st.latest.velocity)
        else
            before = snapshot(st)
            @test_throws ArgumentError step!(st)
            @test isequal(before, snapshot(st))
        end
    end

    # A heavy uniform current of one gives E1 = -1 after rounding.
    # The represented Ampère defect is 2^-54, though (E1-E0)+J is zero.
    fill!(p.weight, one(T))
    p.m = T(0x1p79)
    for limit in (0x1p-55, 0x1p-54)
        st = init!(
            cuda_implicit_empic(
                n,
                T.(n),
                resident(p);
                dt = one(T),
                E = seed(0x1p-54),
                background_charge = -1,
                nonlinear_atol = T(limit),
            ),
        )
        if limit < 0x1p-54
            before = snapshot(st)
            @test_throws ArgumentError step!(st)
            @test isequal(before, snapshot(st))
        else
            step!(st)
            @test st.latest.ampere == 0x1p-54
            @test all(==(-1), snapshot(st).fields.E[2])
        end
    end

    # The unscaled products of v and B overflow, though the Boris
    # rotation and the actual Lorentz impulse are finite and zero.
    if T === Float64
        for charge in (0.0, 1.0)
            tracer = ParticleSet{1,T}(1; q = charge, m = 0x1p79)
            tracer.v[2][1] = tracer.v[3][1] = 0x1p930
            tracer.weight[1] = 0
            B = ntuple(d -> resident(fill(d == 1 ? 0.0 : 0x1p110, n)), 3)
            st = init!(cuda_implicit_empic(n, T.(n), resident(tracer); dt = 1, B))
            step!(st)
            @test only(snapshot(st).species).v == tracer.v
            @test iszero(st.latest.velocity)
        end
    end
end

# A heavy beam drives a uniform one-spacing field change. Its own kick
# is negligible. A tracer sees half that change amplified by q/m = 1024,
# even though the stored electric midpoint equals the opening field.
function endpoint_force(T)
    n = (3,)
    for direction in (-one(T), one(T))
        function state(atol)
            tracer = ParticleSet{1,T}(1; q = 1024, m = 1)
            tracer.weight[1] = 0
            beam = ParticleSet{1,T}(3; q = 1, m = 0x1p79)
            beam.x[1] .= 0:2
            beam.weight .= eps(T)
            beam.v[2] .= -direction
            E = ntuple(d -> resident(fill(d == 2 ? direction : zero(T), n)), 3)
            return init!(
                cuda_implicit_empic(
                    n,
                    T.(n),
                    [resident(tracer), resident(beam)];
                    dt = one(T),
                    E,
                    background_charge = -eps(T),
                    nonlinear_atol = atol,
                    max_iterations = 3,
                ),
            )
        end
        limit = 512eps(T)
        a = snapshot(step!(state(limit)))
        e0 = a.opening.fields.E[2][1]
        e1 = a.fields.E[2][1]
        @test e1 - e0 == direction * eps(T)
        @test (e0 + e1) / 2 == e0
        v = only(a.species[1].v[2])
        @test abs(Rational{BigInt}(v) - 512 * (Rational{BigInt}(e0) + e1)) == limit
        for atol in (nothing, prevfloat(limit))
            st = state(atol)
            before = snapshot(st)
            for _ = 1:2
                @test_throws "iteration limit" step!(st)
                @test isequal(snapshot(st), before)
            end
        end
    end
end

# In three cells k = √3 gives the derivative f[i+1] - f[i-1]. The
# perturbation advances a large transverse field by one spacing at
# two nodes. Both midpoint values round to the uniform opening value.
function midpoint_curls(T)
    n, L = (3,), (T(2π / sqrt(3)),)
    a, b = T(0.5 / eps(T)), T(1 / eps(T) + 4)
    high, low = fill(b, n), T[a+1, a, a]
    @test (b + nextfloat(b)) / 2 == (b + prevfloat(b)) / 2 == b
    for electric in (true, false), limit in (64eps(T), T(1 / 32))
        E = ntuple(d -> resident(d == 2 ? (electric ? low : high) : zeros(T, n)), 3)
        B = ntuple(d -> resident(d == 3 ? (electric ? high : low) : zeros(T, n)), 3)
        h, c = electric ? (1, 1 / 8) : (1 / 64, 8)
        p = resident(lattice(n, T; empty = true))
        st = init!(cuda_implicit_empic(n, L, p; dt = h, c, E, B, nonlinear_atol = limit))
        if limit == 64eps(T)
            before = snapshot(st)
            @test_throws "Maxwell residual" step!(st)
            @test isequal(snapshot(st), before)
        else
            s = snapshot(step!(st))
            residual = electric ? s.latest.ampere : s.latest.faraday
            @test abs(residual - 1 / 64) < eps(T)
        end
    end
end

# Every nonzero longitudinal mode disappears when the two charges
# coincide. The projection must preserve the small signed DC remainder.
function mean_mode(T)
    n = (3,)
    A = T(0x1p65)
    for a in (T[A, 1, -A], T[1, A, -A], T[A, -A, 1])
        seed() = ntuple(d -> resident(d == 1 ? a : zeros(T, 3)), 3)
        vacuum = resident(lattice(n, T; empty = true))
        st = init!(cuda_implicit_empic(n, T.(n), vacuum; dt = 1, E = seed(), B = seed()))
        f = snapshot(st).fields
        @test all(==(T(1 / 3)), f.E[1])
        @test all(==(T(1 / 3)), f.B[1])

        # Each midpoint completes one signed turn and each endpoint two.
        p = ParticleSet{1,T}(3; q = 1, m = T(0x1p79))
        p.x[1] .= T[0, 1, 2]
        p.weight .= abs.(a)
        p.v[1] .= sign.(a)
        fixed = deepcopy(p)
        fixed.q = -one(T)
        fill!(fixed.v[1], zero(T))
        st = init!(
            cuda_implicit_empic(
                n,
                T.(n),
                [resident(p), resident(fixed)];
                dt = 6,
                mobile = (true, false),
            ),
        )
        step!(st)
        s = snapshot(st)
        @test s.species[1].x == p.x
        @test all(iszero, s.fields.rho)
        @test s.fields.Jraw[1] == a
        @test all(==(T(1 / 3)), s.fields.J[1])
        @test all(==(-2), s.fields.E[1])
        @test s.latest.work[2:3] == (-6, -6)
        @test s.latest.work[5] == 6
    end
end

# A transverse stream independent of y requires no current correction.
# Its small sample can change sign in an FFT round trip. At this
# wavelength the curl term is below half a spacing of every sample.
function transverse_streams(n::NTuple{D}, T) where {D}
    dx = ntuple(d -> d == 1 ? T(0x1p75) : one(T), D)
    p = ParticleSet{D,T}(prod(n); q = 1, m = 0x1p79)
    p.weight .= prod(dx)
    for (i, I) in enumerate(CartesianIndices(n)), d = 1:D
        p.x[d][i] = (I[d] - 1) * dx[d]
    end
    a = T === Float32 ? T(0x1p49) : T(0x1p30)
    for sign in (-1, 1), variable_dt in (false, true)
        v = sign .* (D == 1 ? T[a, -a, 0.01] : T[a, 1, -a])
        for (i, I) in enumerate(CartesianIndices(n))
            p.v[2][i] = v[I[1]]
        end
        st = init!(
            cuda_implicit_empic(
                n,
                n .* dx,
                resident(p);
                dt = 1,
                variable_dt,
                background_charge = -1,
            ),
        )
        if D == 1 && !variable_dt && sign == 1
            opening = snapshot(st)
            mktempdir() do dir
                path = joinpath(dir, "old")
                for schema in (1, 2)
                    state = Base.structdiff(opening, (; spectral_mean = nothing))
                    if schema == 1
                        state = Base.structdiff(state, (; relaxation = nothing))
                    end
                    old = (; state..., schema)
                    serialize(path, old)
                    load_checkpoint!(st, path)
                    @test_throws "Maxwell residual" step!(st)
                    @test isequal(snapshot(st), old)
                end
            end
            init!(st)
        end
        h = variable_dt ? T(2) : one(T)
        s = snapshot(step!(st; dt = h))
        raw = s.fields.Jraw[2]
        @test all(raw[I] == v[I[1]] for I in CartesianIndices(n))
        @test s.fields.J[2] == raw
        @test s.fields.E[2] == -h .* raw
        @test s.latest.ampere <= 64eps(T)
        @test s.latest.work[3] == s.latest.work[4]
    end
end

# On this mesh J = (0, Jy(x), Jz(y)) has zero divergence. The second
# stream varies along y but cannot enter the longitudinal projection.
# Every y velocity gives complete turns at the midpoint and endpoint.
# Transforming Jy back from its spectrum can reverse its weak sample.
function crossed_streams(T)
    n = (3, 3)
    dx = (T(0x1p75), T === Float32 ? T(0x1p-10) : T(0x1p-28))
    a = 3 * (T === Float32 ? T(0x1p47) : T(0x1p29))
    p = ParticleSet{2,T}(prod(n); q = 1, m = 0x1p79)
    p.weight .= prod(dx)
    for (i, I) in enumerate(CartesianIndices(n))
        p.x[1][i], p.x[2][i] = (Tuple(I) .- 1) .* dx
        p.v[2][i] = (a, -a, 6dx[2])[I[1]]
        p.v[3][i] = (I[2] - 1) * dx[2] / 32
    end
    # A second control varies the density along y but leaves it
    # unchanged over the step. Its electric field is below half
    # a spacing even at the weak sample.
    positive, negative = deepcopy(p), deepcopy(p)
    negative.q = -one(T)
    for (i, I) in enumerate(CartesianIndices(n))
        positive.weight[i] *= eps(T) * (I[2] == 2)
        negative.weight[i] *= eps(T) * (I[2] == 3)
    end
    for variable_dt in (false, true), fixed in (false, true)
        rows = fixed ? resident.([p, positive, negative]) : [resident(p)]
        st = cuda_implicit_empic(
            n,
            n .* dx,
            rows;
            dt = 1,
            variable_dt,
            mobile = fixed ? (true, false, false) : (true,),
            c = 0x1p-40,
            background_charge = -1,
        )
        h = variable_dt ? T(2) : one(T)
        s = snapshot(step!(init!(st); dt = h))
        @test s.species[1].x == p.x
        @test s.fields.rho == s.opening.fields.rho
        @test maximum(abs, s.fields.rho) == (fixed ? eps(T) : zero(T))
        @test all(d -> vec(s.fields.Jraw[d]) == p.v[d], 1:3)
        @test s.fields.J == s.fields.Jraw
        @test s.fields.E[2] == -h .* s.fields.Jraw[2]
        @test s.latest.work[3] == s.latest.work[4]
    end
end

# Each beam travels exactly one cell. The opening density is h times
# (-2, 1, 1) along y and the final density is (2, -1, -1) along x.
# D_y J_y = (-2, 1, 1) and mean(J_y) = 2 determine all three samples.
function crossed_charges()
    n = (3, 3)
    h = 0x1p-65
    rows = [ParticleSet{2,Float64}(9; q, m = 8192) for q in (1, -1, 1, -1)]
    for (i, I) in enumerate(CartesianIndices(n))
        for p in rows
            p.x[1][i], p.x[2][i] = Tuple(I) .- 1
        end
        rows[1].weight[i] = rows[2].weight[i] = I[1]
        rows[3].weight[i] = h * I[2]
        rows[4].weight[i] = h * mod1(I[2] - 1, 3)
        rows[1].v[1][i] = rows[3].v[2][i] = inv(h)
    end
    for variable_dt in (false, true)
        st = cuda_implicit_empic(
            n,
            Float64.(n),
            resident.(rows);
            dt = variable_dt ? 2h : h,
            variable_dt,
            mobile = (true, false, true, false),
        )
        s = snapshot(step!(init!(st); dt = h))
        @test s.opening.fields.rho[1, :] == h .* [-2, 1, 1]
        @test s.fields.rho[:, 1] == [2, -1, -1]
        @test s.fields.Jraw[2][1, :] == [2, 1.5, 2.5]
        c = 3sqrt(3) / (2π)
        @test maximum(abs, s.fields.J[2][1, :] - [2, 2 - c, 2 + c]) <= 64eps(Float64)
    end
end

# Each marker fills exactly one cell. Reordering the axes leaves the
# charge neutral even when the product of the first two spacings alone
# overflows, vanishes, or rounds to the smallest subnormal.
function anisotropic_volume()
    n = (3, 3, 3)
    lo, hi = Float32(0x1p-75), Float32(0x1p75)
    for spacing in ((hi, hi, lo), (lo, lo, hi), (1.5f0 * lo, lo, hi))
        volume = Float32(prod(Float64.(spacing)))
        for dx in (spacing, reverse(spacing))
            p = ParticleSet{3,Float32}(prod(n); q = 1, m = 1)
            p.weight .= volume
            for (i, I) in enumerate(CartesianIndices(n)), d = 1:3
                p.x[d][i] = (I[d] - 1) * dx[d]
            end
            st = cuda_implicit_empic(n, n .* dx, resident(p); dt = 1, background_charge = -1)
            @test st.g.volume === volume
            s = snapshot(step!(init!(st)))
            @test all(iszero, s.fields.rho)
            @test s.relaxation == 0.8
            @test all(iszero, s.latest.work)
        end
    end
    for width in (lo, hi)
        p = ParticleSet{3,Float32}(0; q = 1, m = 1)
        @test_throws ArgumentError cuda_implicit_empic(n, n .* width, resident(p); dt = 1)
    end
end

# Multiplying these adjacent constants by the odd FFT length gives the
# same rounded number. DC Ampère must still resolve their difference.
function adjacent_means()
    n = (3,)
    a = 0.05 * 0x1p36
    @test 3a == 3nextfloat(a)
    p = lattice(n, Float64)
    p.q, p.m = 1.0, 0x1p79
    fill!(p.v[2], a)
    E = ntuple(d -> resident(fill(d == 2 ? nextfloat(a) : 0.0, n)), 3)
    st = init!(cuda_implicit_empic(n, Float64.(n), resident(p); dt = 1, background_charge = -1, E))
    s = snapshot(step!(st))
    @test s.fields.J[2] == s.fields.Jraw[2] == fill(a, n)
    @test s.fields.E[2] == fill(eps(a), n)
    @test iszero(s.latest.ampere)
end

# The signed DC sum lies between binary64 numbers but its mean is
# exactly representable. Rounding before division loses one spacing.
function varying_means()
    n = (3,)
    a = 0.05 * 0x1p36
    spacing = eps(a)
    dx = spacing / 2
    L = (3dx,)
    field(v) = (resident(v), resident(zeros(n)), resident(zeros(n)))
    for k in (7, 19), direction in (-1, 1)
        x = direction * (a + k * spacing)
        mean = x + direction * spacing
        v = [x, x, x + 3direction * spacing]
        @test sum(Rational{BigInt}, v) == 3Rational{BigInt}(mean)
        @test sum(v) / 3 != mean
        p = ParticleSet{1,Float64}(0; q = 1, m = 1)
        st = cuda_implicit_empic(n, (3.0,), resident(p); dt = 1, E = field(v))
        @test snapshot(init!(st)).fields.E[1] == fill(mean, n)

        # Every velocity wraps exactly at both endpoints and the midpoint.
        p = ParticleSet{1,Float64}(3; q = 1, m = 0x1p79)
        p.x[1] .= dx .* (0:2)
        p.weight .= dx
        p.v[1] .= v
        @test all(u -> iszero(rem(u, 2only(L))), v)
        for variable_dt in (false, true)
            create() = cuda_implicit_empic(
                n,
                L,
                resident(p);
                dt = 1,
                variable_dt,
                background_charge = -1,
                E = field(fill(mean, n)),
            )
            st = init!(create())
            opening = snapshot(st)
            s = snapshot(step!(st))
            @test s.fields.Jraw[1] == v
            @test s.fields.J[1] == fill(mean, n)
            @test all(iszero, s.fields.E[1])
            @test iszero(s.latest.ampere)
            if !variable_dt
                # Old files keep their exact proposal and DC rule.
                # A resolved error in that rule must reject the step.
                mktempdir() do dir
                    path = joinpath(dir, "old")
                    for schema in (1, 2)
                        state = Base.structdiff(opening, (; spectral_mean = nothing))
                        if schema == 1
                            state = Base.structdiff(state, (; relaxation = nothing))
                        end
                        old = (; state..., schema)
                        serialize(path, old)
                        restored = load_checkpoint!(create(), path)
                        @test isequal(snapshot(restored), old)
                        @test_throws ArgumentError step!(restored)
                        @test isequal(snapshot(restored), old)
                    end
                end
            end
        end
    end
end

# No curl enters a zero-duration check. Taking the difference between
# two admitted fields for that unused curl can exceed the FFT bound.
function projection_range()
    n = (3,)
    p = ParticleSet{1,Float64}(0; q = 1, m = 1)
    for sign in (-1, 1)
        a = sign * 0.75 * 0x1p400
        E = (resident(zeros(n)), resident([a, -a, 0.0]), resident(zeros(n)))
        st = init!(cuda_implicit_empic(n, (3.0,), resident(p); dt = 1, E))
        s = snapshot(st)
        @test maximum(abs, s.fields.E[2] .- [a, -a, 0.0]) <= eps(abs(a))
        @test isequal(snapshot(step!(st; dt = 0)), s)
    end
end

# The largest duration permitted by this charge-to-mass ratio is one.
# The two rational inputs bracket the halfway value above one. Converting
# numerator and denominator separately reverses both rounding decisions.
function rational_intervals(T)
    a = 1 << (precision(T) + 1)
    inside = (a + 3) // (a + 1)
    outside = (a + 9) // (a + 6)
    @test inside < (big(a) + 2) // big(a) < outside
    for variable_dt in (false, true)
        make(dt) = cuda_implicit_empic(
            (3,),
            (T(3),),
            resident(ParticleSet{1,T}(0; q = 0x1p81, m = 1));
            dt,
            variable_dt,
        )
        @test_throws ArgumentError make(outside)
        st = init!(make(inside))
        @test st.dt === one(T)
        opening = snapshot(st)
        for h in (outside, 1 // 0, 1 // (big(1) << 2048))
            @test_throws ArgumentError step!(st; dt = h)
            @test isequal(snapshot(st), opening)
        end
        step!(st; dt = inside)
        @test st.time === one(T)
        @test st.step == 1
    end
end

# Midpoint rotations commute for this uniform mode. An unequal schedule
# therefore has an independent exact solution for each accepted state.
function unequal_intervals(n, T, shape)
    make(; empty = false, variable_dt = true) =
        homogeneous(n, T, shape; fixed = true, empty, variable_dt)
    st = init!(make())
    fixed = init!(make(; variable_dt = false))
    opening = snapshot(st)
    @test opening.schema === 3
    @test opening.interval === (start = zero(T), prior = 0, dt = zero(T))
    @test st.configuration.duration_bounds === (T(0x1p-79), T(0x1p80))
    @test_throws ArgumentError step!(fixed; dt = 1 / 16)
    for dt in (prevfloat(T(0x1p-79)), nextfloat(T(0x1p80)), -1, Inf, NaN)
        @test_throws ArgumentError step!(st; dt)
        @test isequal(snapshot(st), opening)
    end
    phase = 0.0
    clock = zero(T)
    for (j, dt) in enumerate(T.((1 / 8, 3 / 32, 1 / 10, 1 / 16, 1 / 7, 1 / 4)))
        old = clock
        clock += dt
        phase += 2atan(Float64(dt) / 2)
        @test step!(st; dt) === st
        data = snapshot(st)
        if j == 1
            baseline = snapshot(step!(fixed))
            for k in (:species, :offsets, :opening, :fields, :latest)
                @test isequal(data[k], baseline[k])
            end
        end
        @test data.time === clock && data.step === j
        @test data.interval === (start = old, prior = j - 1, dt = dt)
        @test data.latest.iterations == 2
        @test maximum(abs, data.fields.E[2] .- sin(phase) / 8) < 100eps(T)
        @test maximum(abs, data.species[1].v[2] .- cos(phase) / 8) < 100eps(T)
        @test isequal(data.species[2], opening.species[2])
        d = cuda_implicit_em_host_diagnostics(st)
        @test d.interval === data.interval
        @test sum(d.defects) == data.latest.work[1] + data.latest.work[5]
        @test maximum(abs, d.defects) <= prod(n) * 8eps(T)
    end
    a = snapshot(st)
    for dt in (T(0x1p-79), T(8))
        @test_throws ArgumentError step!(st; dt)
        @test isequal(snapshot(st), a)
    end
    @test step!(st; dt = 0) === st
    @test isequal(snapshot(st), a)
    mktempdir() do dir
        raw, arc = joinpath(dir, "state"), joinpath(dir, "archive")
        save_checkpoint(raw, st)
        archive_run(arc, st; rng_seed = 17)
        fixed_state = snapshot(fixed)
        @test_throws ArgumentError load_checkpoint!(fixed, raw)
        @test isequal(snapshot(fixed), fixed_state)
        continued = snapshot(step!(st; dt = T(1 / 5)))
        for (restore, path) in ((load_checkpoint!, raw), (load_archive!, arc))
            live = make(; empty = true)
            @test restore(live, path) === live
            @test isequal(snapshot(live), a)
            @test isequal(snapshot(step!(live; dt = T(1 / 5))), continued)
            init!(live)
            @test snapshot(live).interval === opening.interval
        end
        i = a.interval
        h = T(1 / 8)
        for changed in (
            (; a..., schema = 2),
            (; a..., interval = (; i..., prior = i.prior + 1)),
            (; a..., time = nextfloat(a.time)),
            (; a..., interval = (; i..., dt = h), time = i.start + h),
            (; a..., interval = (; i..., start = zero(T)), time = i.dt),
            (; a..., interval = (; i..., start = T(0x1p-80)), time = i.dt),
        )
            serialize(raw, changed)
            @test_throws ArgumentError load_checkpoint!(st, raw)
            @test isequal(snapshot(st), continued)
        end
    end
end

@testset "Initial Gauss and magnetic divergence across a uniform offset" begin
    n = (7, 11, 3)
    make() = cuda_implicit_empic(
        n,
        Float64.(n),
        resident(lattice(n, Float64; empty = true));
        dt = 1 / 4,
        c = 2,
    )
    st = init!(make())
    prior = snapshot(st)
    # On the odd y grid the largest derivative of one pulse is at
    # its nearest neighbor. Three spacings pass, five exceed 256 eps.
    level = 120.0
    unit = eps(level) * pi / (11sinpi(1 / 11))
    @test 3unit < 256eps() < 5unit
    mktempdir() do dir
        path = joinpath(dir, "initial")
        for field in (:E, :B), sign in (-1, 1)
            state = deepcopy(prior)
            a = getproperty(state.fields, field)[2]
            fill!(a, sign * level)
            a[:, 1, :] .= sign * prevfloat(level, 3)
            serialize(path, state)
            load_checkpoint!(st, path)
            @test isequal(snapshot(st), state)
            held = snapshot(st)
            a[:, 1, :] .= sign * prevfloat(level, 5)
            serialize(path, state)
            @test_throws "constraint residual" load_checkpoint!(st, path)
            @test isequal(snapshot(st), held)
        end
    end
end

@testset "Oblique vacuum modes on a uniform electric field" begin
    for (n, level, scale) in (((7, 11, 3), 192.0, 2), ((3, 5, 3), 320.0, 12))
        wave = [
            scale * eps(level) * cospi(2 * ((I[1] - 1) / n[1] + (I[2] - 1) / n[2])) for
            I in CartesianIndices(n)
        ]
        function make(atol)
            built = cuda_implicit_empic(
                n,
                Float64.(n),
                resident(lattice(n, Float64; empty = true));
                dt = 1 / 4,
                c = 2,
                nonlinear_atol = 1e-10,
                constraint_atol = atol,
            )
            fill!(built.fields.E[2], level)
            copyto!(built.fields.B[3], wave)
            CUDA.synchronize()
            return init!(built)
        end
        # A loose gate exposes the actual rounded candidate. Check
        # its divergence with the odd-grid differentiation matrix.
        loose = make(1e-10)
        step!(loose)
        fields = snapshot(loose).fields
        derivative = map(CartesianIndices(n)) do I
            sum(1:3) do d
                a = fields.E[d]
                sum(1:n[d]) do j
                    k = I[d] - j
                    iszero(k) && return 0.0
                    value = a[Base.setindex(Tuple(I), j, d)...]
                    (value - a[I]) * pi * (-1)^abs(k) / (n[d] * sinpi(k / n[d]))
                end
            end
        end
        tol = 256eps()
        st = make(tol)
        if maximum(abs, derivative) <= tol
            @test step!(st) === st
            state = snapshot(st)
            @test isequal(state.fields, fields)
            @test state.latest.gauss <= tol
            mktempdir() do dir
                path = joinpath(dir, "oblique")
                save_checkpoint(path, st)
                fresh = make(tol)
                load_checkpoint!(fresh, path)
                @test isequal(snapshot(fresh), state)
            end
        else
            prior = snapshot(st)
            @test_throws "constraint residual" step!(st)
            @test isequal(snapshot(st), prior)
        end
    end
end

@testset "Prescribed spectral intervals" begin
    for T in (Float32, Float64)
        rational_intervals(T)
    end
    for T in (Float32, Float64), (n, shape) in (((5,), CIC()), ((5, 3), TSC()), ((5, 3, 3), PCS()))
        @testset "$T $n $shape" begin
            unequal_intervals(n, T, shape)
        end
    end
end

@testset "Coupled CUDA spectral midpoint PIC" begin
    anisotropic_volume()
    crossed_charges()
    adjacent_means()
    varying_means()
    projection_range()
    for T in (Float32, Float64)
        @testset "Oscillator $T $n $shape" for n in ((5,), (5, 3), (5, 3, 3)),
            shape in (CIC(), TSC(), PCS())

            oscillator(n, T, shape)
        end
        @testset "Replay $T $n" for n in ((5,), (5, 3), (5, 3, 3))
            restart(n, T)
        end
        @testset "Mean current response $T" begin
            uniform_response(T)
            coupled_response(T)
        end
        @testset "Represented endpoint defects $T" begin
            endpoint_residuals(T)
            endpoint_force(T)
            midpoint_curls(T)
        end
        @testset "Signed constant mode $T" begin
            mean_mode(T)
            crossed_streams(T)
            for n in ((3,), (3, 3), (3, 3, 3))
                transverse_streams(n, T)
            end
        end
        @testset "Atomic rejection $T" begin
            rejection(T)
            opening_constraints(T)
            inventory_binding(T)
        end
    end
end

@testset "Implicit spectral EM replays the rounded cell quotient" begin
    # The quotient in schemas 1–4 is rounded before the CIC subtraction.
    # Replacing it with a local knot distance changes the opening charge.
    p = ParticleSet{1,Float64}(1; q = -1, m = 1)
    p.x[1][1] = 0.6
    p.weight[1] = 1
    st = init!(
        cuda_implicit_empic(
            (5,),
            (1.0,),
            resident(p);
            dt = 1 / 64,
            shape = CIC(),
            background_charge = 1,
        ),
    )
    dx = 1 / 5
    @test snapshot(st).fields.rho[3] == 1 - (3 - 0.6 / dx) / dx

    # The midpoint offset survives in the drift but cannot change the
    # rounded quotient. Both raw currents must keep the same support.
    for T in (Float32, Float64)
        p = lattice((5,), T)
        fill!(p.v[2], zero(T))
        p.v[1][4] = T(2)^(-50)
        st = init!(
            cuda_implicit_empic(
                (5,),
                (T(5),),
                resident(p);
                dt = T(1 / 64),
                shape = CIC(),
                background_charge = 1,
            ),
        )
        a = snapshot(step!(st))
        @test only(a.offsets)[1][4] == 2.0^(-56)
        @test iszero(a.fields.Jraw[1][5])
    end
end

# A uniform current changes the mean electric field but cancels
# from div J. The only charge change is a small one-cell flight.
@testset "Integrated continuity beside a uniform stream" begin
    n, dx = 9, 1 / 32
    function stream(sign, speed, variable_dt, amplitude = 96256)
        rows = [
            ParticleSet{1,Float64}(count; q, m = 0x1p79) for
            (count, q) in ((n, sign), (1, sign), (1, -sign))
        ]
        rows[1].x[1] .= (0:(n-1)) .* dx
        rows[1].weight .= dx
        rows[1].v[1] .= speed
        for j = 2:3
            rows[j].x[1][1] = dx
            rows[j].weight[1] = amplitude * eps() * dx
        end
        rows[2].v[1][1] = dx
        E = ntuple(d -> resident(fill(d == 1 ? sign * speed : 0.0, n)), 3)
        return init!(
            cuda_implicit_empic(
                (n,),
                (n * dx,),
                resident.(rows);
                dt = 1,
                variable_dt,
                mobile = (true, true, false),
                background_charge = -sign,
                E,
            ),
        )
    end
    # Independent odd-grid spectral differentiation of the stored
    # current. Subtract a constant before forming each row sum.
    function residual(J, change)
        return maximum(1:n) do i
            div = sum(1:n) do j
                k = i - j
                iszero(k) && return 0.0
                (J[j] - J[i]) * pi * (-1)^abs(k) / (n * dx * sinpi(k / n))
            end
            abs(change[i] + div)
        end
    end
    # At 128 whole turns these represented samples from the original
    # solve fail the 256 epsilon bound despite its 194.14 epsilon report.
    change = [0, -96256, 96256, 0, 0, 0, 0, 0, 0] .* eps()
    J = 36 .+ [-448, 1760, 1760, -448, 256, -256, 192, -256, 256] .* eps()
    @test 469eps() < residual(J, change) < 470eps()
    for sign in (-1, 1), variable in (false, true)
        st = stream(sign, 36.0, variable)
        before = snapshot(st)
        for _ = 1:2
            @test_throws "constraint residual" step!(st)
            @test isequal(before, snapshot(st))
        end
        # At 64 turns the uncentered transform gives 311 epsilon
        # for a smaller flight charge. The stored current passes the
        # same bound under independent differentiation.
        accurate = stream(sign, 18.0, variable, 6248)
        resolved = snapshot(step!(accurate))
        error = residual(resolved.fields.J[1], resolved.fields.rho)
        @test 117eps() < error < 118eps()
        @test resolved.latest.continuity <= 256eps()
        mktempdir() do dir
            path = joinpath(dir, "resolved")
            save_checkpoint(path, accurate)
            load_checkpoint!(st, path)
            @test isequal(snapshot(st), resolved)
        end
        # Two turns leave more resolution in the same current.
        ok = stream(sign, 9 / 16, variable)
        saved = snapshot(step!(ok))
        @test saved.fields.rho == sign .* change
        @test residual(saved.fields.J[1], saved.fields.rho) <= 256eps()
        mktempdir() do dir
            path = joinpath(dir, "stream")
            save_checkpoint(path, ok)
            load_checkpoint!(st, path)
            @test isequal(snapshot(st), saved)
        end
    end
end
