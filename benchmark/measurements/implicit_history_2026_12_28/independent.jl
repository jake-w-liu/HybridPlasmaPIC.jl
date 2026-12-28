# Independent random-position CIC loading and dense coupled midpoint test.
using HybridPlasmaPIC, LinearAlgebra, Random, Test
const distributed = "mpi" in ARGS
if distributed
    using MPI, PencilArrays, PencilFFTs
    ensure_mpi_initialized!()
    const comm = MPI.COMM_WORLD
    @assert MPI.Comm_size(comm) == 2
end
const root = !distributed || MPI.Comm_rank(comm) == 0
const side = 3
const shape = (side, side, side)
const cells = CartesianIndices(shape)
const N = length(cells)
const xyz = [Float64(Tuple(cells[i])[d] - 1) for i = 1:N, d = 1:3]
const h = 1 / 16
const tol = 1e-10
const grid =
    distributed ? distributed_fourier_grid(shape, Float64.(shape); process_grid = (2, 1)) :
    FourierGrid(shape, Float64.(shape))
gmax(v) = distributed ? MPI.Allreduce(v, max, comm) : v
gsum(v) = distributed ? MPI.Allreduce(v, +, comm) : v
function note(x)
    root && println(x)
    root && flush(stdout)
end
function derivative(axis)
    D = zeros(N, N)
    for i = 1:N, j = 1:N
        i == j && continue
        any(k -> k != axis && xyz[i, k] != xyz[j, k], 1:3) && continue
        r = Int(xyz[i, axis] - xyz[j, axis])
        D[i, j] = (π / side) * (iseven(r) ? 1 : -1) / sinpi(r / side)
    end
    D
end
const D = ntuple(derivative, 3)
const helmholtz = sum(d * d for d in D) + fill(inv(N), N, N)
const grad = ntuple(d -> D[d] / helmholtz, 3)
divergence(A) = sum(D[d] * A[:, d] for d = 1:3)
function curl(A)
    B = similar(A)
    for d = 1:3
        i, j = mod1(d + 1, 3), mod1(d + 2, 3)
        B[:, d] = D[i] * A[:, j] - D[j] * A[:, i]
    end
    B
end
function project(A, charge = zeros(N))
    delta = charge - divergence(A)
    A + hcat((g * delta for g in grad)...)
end
function weights(x)
    S = zeros(size(x, 1), N)
    for i in axes(x, 1), j = 1:N
        S[i, j] = prod(d -> max(0.0, 1 - abs(rem(x[i, d] - xyz[j, d], side, RoundNearest))), 1:3)
    end
    @assert maximum(abs, sum(S; dims = 2) .- 1) <= 8eps()
    S
end
function nodes!(target, source)
    a = distributed ? PencilArrays.global_view(target) : target
    for i in CartesianIndices(a)
        a[i] = source[LinearIndices(shape)[i]]
    end
end
function fielddiff(target, source)
    a = distributed ? PencilArrays.global_view(target) : target
    maximum(i -> abs(a[i] - source[LinearIndices(shape)[i]]), CartesianIndices(a))
end
function trial(m, seed; moving = false)
    rng = Xoshiro(seed)
    x = side * rand(rng, 2m, 3)
    v = rand(rng, 2m, 3) .- 0.5
    moving && (v[:, 2] .+= 40.0)
    q = repeat([-1.0, 1.0]; inner = m)
    mass = repeat([1.0, 2.0]; inner = m)
    ps =
        [ParticleSet{3,Float64}(root ? m : 0; q = a, m = b) for (a, b) in ((-1.0, 1.0), (1.0, 2.0))]
    if root
        for (j, p) in enumerate(ps)
            ids = (1:m) .+ (j - 1) * m
            for d = 1:3
                p.x[d] .= x[ids, d]
                p.v[d] .= v[ids, d]
            end
            p.id .= ids
            p.tag .= 10 + j
            p.weight .= 1 / m
        end
    end
    opts = (;
        c = 2,
        nonlinear_rtol = 0,
        nonlinear_atol = tol,
        component_forcing = true,
        reduce_turns = true,
    )
    model =
        distributed ? distributed_implicit_empic(grid, ps; opts...) :
        ImplicitEMPICStepper(grid, CIC(), ps; opts...)
    rawE = [2.0^(-d - 2) * sinpi(2xyz[j, mod1(d + 1, 3)] / 3) for j = 1:N, d = 1:3]
    B = [2.0^(-d - 3) * cospi(2xyz[j, mod1(d + 2, 3)] / 3) for j = 1:N, d = 1:3]
    for d = 1:3
        nodes!(model.fields.E[d], rawE[:, d])
        nodes!(model.fields.B[d], B[:, d])
    end
    init!(model, ps)
    rho = weights(x)' * (q / m)
    err = gmax(fielddiff(model.fields.rho_np1, rho))
    @assert err <= 128tol
    E = project(rawE, rho)
    return model, (; m, x, v, q, mass, E, B, rho), err
end
function reference(s; wrong = :none)
    (; m, x, v, q, mass, E, B, rho) = s
    x1, V, A, F = x, v, E, B
    for iter = 1:100
        vm = (v + V) / 2
        S = weights(mod.(x + h / 2 * vm, side))
        x1 = mod.(x + h * vm, side)
        rho1 = weights(x1)' * (q / m)
        raw = S' * ((q / m) .* vm)
        J = project(raw, (rho - rho1) / h)
        em = (E + project(A, rho1)) / 2
        bm = (B + project(F)) / 2
        ep, bp = S * em, S * bm
        force = copy(ep)
        for i = 1:2m
            force[i, :] .+= cross(vm[i, :], bp[i, :])
        end
        vel = v + (wrong === :kick ? -h : h) * ((q ./ mass) .* force)
        e = E + h * ((wrong === :curl ? -4 : 4) * curl(bm) + (wrong === :current ? 1 : -1) * J)
        b = B - h * curl(em)
        err = maximum((maximum(abs, vel - V), maximum(abs, e - A), maximum(abs, b - F)))
        V, A, F = vel, e, b
        if err < 2e-14
            dk = sum((mass / m) .* (V .^ 2 - v .^ 2)) / 2
            du = sum(A .^ 2 - E .^ 2 + 4 * (F .^ 2 - B .^ 2)) / 2
            wp = h * sum((q / m) .* vm .* ep)
            wr = h * sum(raw .* em)
            wc = h * sum(J .* em)
            return (; V, E = A, B = F, x1, rho1, J, raw, iter, err, work = (dk, du, wp, wr, wc))
        end
    end
    error("Independent midpoint iteration did not converge")
end
function field_error(model, ref)
    errs = [fielddiff(model.fields.rho_np1, ref.rho1)]
    for (name, A) in ((:E, ref.E), (:B, ref.B), (:J, ref.J), (:Jraw, ref.raw))
        for d = 1:3
            push!(errs, fielddiff(getproperty(model.fields, name)[d], A[:, d]))
        end
    end
    gmax(maximum(errs))
end
function compare(m)
    st, s, _ = trial(m, 900101 + 100m; moving = true)
    ref = reference(s)
    measurement = @timed step!(st, st.owners, h)
    f = field_error(st, ref)
    p = 0.0
    count = 0
    ids = zeros(Int, 2m)
    for (j, ps) in enumerate(st.owners), k in eachindex(ps.weight)
        id = Int(ps.id[k])
        ids[id] += 1
        @assert ps.tag[k] == 10 + j && ps.weight[k] == 1 / m && ((j - 1) * m < id <= m * j)
        for d = 1:3
            p = max(p, abs(ps.x[d][k] - ref.x1[id, d]), abs(ps.v[d][k] - ref.V[id, d]))
            if distributed
                @test 1 + floor(Int, ps.x[d][k]) in
                      axes(PencilArrays.global_view(st.fields.rho_np1), d)
            end
        end
        count += ps.x[2][k] < s.x[id, 2]
    end
    p = gmax(p)
    seams = gsum(count)
    @test seams > 0
    @test all(==(1), gsum(ids))
    r = implicit_em_diagnostics(st).last_report
    @test max(r.electric_residual, r.magnetic_residual, r.velocity_residual) <= tol
    @test max(r.continuity, r.gauss, r.magnetic_divergence) <= 256eps()
    @test r.delta_kinetic + r.delta_field == sum(r.defects)
    w = maximum(
        abs,
        map(
            -,
            Float64.((r.delta_kinetic, r.delta_field, r.particle_work, r.raw_work, r.current_work)),
            ref.work,
        ),
    )
    @test max(f, p, w) <= 128tol
    discr = map((:curl, :current, :kick)) do wrong
        other = reference(s; wrong)
        max(field_error(st, other), maximum(abs, other.V - ref.V))
    end
    @test minimum(discr) > 100 * 128tol
    note((;
        m,
        f,
        p,
        w,
        seams,
        iterations = ref.iter,
        error = ref.err,
        discr,
        newton = r.newton_iterations,
        linear = r.linear_iterations,
        seconds = gmax(measurement.time),
        bytes = gmax(measurement.bytes),
    ))
end
function sample(m)
    trials = 48
    obs = Float64[]
    worst = 0.0
    for j = 1:trials
        st, s, err = trial(m, 900000 + 100m + j)
        push!(obs, gsum(sum(abs2, parent(st.fields.rho_np1))))
        worst = max(worst, err)
    end
    C = (2 / 3)^3
    A = (7 / 15)^3 - C^2
    B = 1 / (8N) - 1 / N^2
    expected = 2 * (C - 1 / N) / m
    stderr = sqrt((2m * A + 4m * (2m - 1) * B) / (m^4 * trials))
    observed = sum(obs) / trials
    z = (observed - expected) / stderr
    @test abs(z) <= 3.5
    note((; m, expected, observed, z, stderr, worst))
    sqrt(observed)
end
@testset "Independent positions, full implicit solve" begin
    note((;
        VERSION,
        source = pathof(HybridPlasmaPIC),
        threads = Threads.nthreads(),
        blas = BLAS.get_num_threads(),
        distributed,
    ))
    rms = map(sample, (4, 16, 64))
    exponent = log(rms[1] / rms[3]) / log(16)
    @test 0.2 <= exponent <= 0.8
    note((; rms, exponent))
    for m in (4, 16, 64)
        compare(m)
    end
    note((; peak = gmax(Sys.maxrss())))
end

# Add to the independent random-position eigensystem and grid update.
function timed_ensemble(m)
    trials = 48
    free = Float64[]
    final = Float64[]
    worst = zeros(3)
    maxiters = 0
    t = 0.0
    bytes = 0
    for j = 1:trials
        st, s, _ = trial(m, 910000 + 100m + j)
        ref = reference(s)
        rho_free = weights(mod.(s.x + h * s.v, side))' * (s.q / m)
        push!(free, sum(abs2, rho_free))
        measurement = @timed step!(st, st.owners, h)
        t += measurement.time
        bytes += measurement.bytes
        f = field_error(st, ref)
        p = 0.0
        ids = zeros(Int, 2m)
        for (species, ps) in enumerate(st.owners), k in eachindex(ps.weight)
            idx = Int(ps.id[k])
            ids[idx] += 1
            @assert ps.tag[k] == 10 + species &&
                    ps.weight[k] == 1 / m &&
                    ((species - 1) * m < idx <= m * species)
            for d = 1:3
                p = max(p, abs(ps.x[d][k] - ref.x1[idx, d]), abs(ps.v[d][k] - ref.V[idx, d]))
                if distributed
                    @assert 1 + floor(Int, ps.x[d][k]) in
                            axes(PencilArrays.global_view(st.fields.rho_np1), d)
                end
            end
        end
        p = gmax(p)
        @test all(==(1), gsum(ids))
        r = implicit_em_diagnostics(st).last_report
        maxiters = max(r.newton_iterations, maxiters)
        @test max(r.electric_residual, r.magnetic_residual, r.velocity_residual) <= tol
        @test max(r.continuity, r.gauss, r.magnetic_divergence) <= 256eps()
        @test r.delta_kinetic + r.delta_field == sum(r.defects)
        w = maximum(
            abs,
            map(
                -,
                Float64.((
                    r.delta_kinetic,
                    r.delta_field,
                    r.particle_work,
                    r.raw_work,
                    r.current_work,
                )),
                ref.work,
            ),
        )
        @test max(f, p, w) <= 128tol
        worst .= max.(worst, (f, p, w))
        push!(final, gsum(sum(abs2, parent(st.fields.rho_np1))))
    end
    C = (2 / 3)^3
    A = (7 / 15)^3 - C^2
    B = 1 / (8N) - 1 / N^2
    expected = 2 * (C - 1 / N) / m
    stderr = sqrt((2m * A + 4m * (2m - 1) * B) / (m^4 * trials))
    z = (sum(free) / trials - expected) / stderr
    @test abs(z) <= 3.5
    observed = sqrt(sum(final) / trials)
    note((;
        m,
        free = sqrt(sum(free) / trials),
        observed,
        z,
        worst,
        maxiters,
        seconds = gmax(t),
        bytes = gmax(bytes),
    ))
    observed
end
@testset "Independent positions and velocities, measured after 144 coupled steps" begin
    note((;
        VERSION,
        source = pathof(HybridPlasmaPIC),
        threads = Threads.nthreads(),
        blas = BLAS.get_num_threads(),
        distributed,
    ))
    rms_final = map(timed_ensemble, (4, 16, 64))
    exponent_final = log(rms_final[1] / rms_final[3]) / log(16)
    @test 0.2 <= exponent_final <= 0.8
    note((; rms_final, exponent_final, peak = gmax(Sys.maxrss())))
end
