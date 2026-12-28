using HybridPlasmaPIC, Test, LinearAlgebra, FFTW
const H = HybridPlasmaPIC
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
@show VERSION Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads() pathof(H)
function check(g, W, middle, positive, turns, shift, forcing)
    T = Float32
    n = g.n
    cs = CartesianIndices(n)
    mass = T(4096) * W
    ps = [ParticleSet{3,T}(length(cs); q, m = mass) for q in (1, -1)]
    for (j, c) in enumerate(cs)
        k = mod1(c[3] + shift, 3)
        for p in ps
            p.id[j] = j
            p.weight[j] = k == 2 ? T(middle) : W
            for d = 1:3
                p.x[d][j] = c[d] - 1
            end
        end
        ps[1].v[3][j] = (k == 3 ? -positive : positive)
    end
    u = copy(ps[1].v[3])
    opts = (;
        mobile = [true, false],
        c = 2,
        nonlinear_atol = 128eps(T),
        nonlinear_rtol = 0,
        reduce_turns = true,
        max_jv_shrink = 0,
        component_forcing = forcing,
    )
    st = ImplicitEMPICStepper(g, CIC(), ps; opts...)
    init!(st, ps)
    vals = (; n, W, middle, positive, turns, shift, forcing)
    h = T(6 * turns)
    try
        step!(st, ps, h)
    catch e
        e isa ImplicitEMConvergenceError || rethrow()
        @assert st.step[] == 0 && !st.busy
        return (; vals, status = e.reason)
    end
    r = st.last_report
    @assert max(r.velocity_residual, r.electric_residual, r.magnetic_residual) <= 128eps(T)
    @assert max(r.gauss, r.continuity, r.magnetic_divergence) <= 256eps(T)
    @assert r.energy_change == sum(r.defects)
    v = ps[1].v[3]
    E = st.fields.E[3]
    # At the actual gather, evaluate the whole Boris kick as an exact rational.
    # This test is separate from the native residual and uses the same positions.
    if any(v .== u)
        Q = Rational{BigInt}
        a = Q(h) / (2 * Q(mass))
        native = full = stationary = 0
        for k in eachindex(v)
            v[k] == u[k] || continue
            stationary += 1
            native += !iszero(st.work.residual[2length(v)+k])
            e = Q[a * p[k] for p in st.work.Ep]
            b = Q[a * p[k] for p in st.work.Bp]
            minus = Q[0, 0, u[k]] + e
            prime = minus + cross(minus, b)
            plus = minus + cross(prime, 2b / (1 + dot(b, b))) + e
            full += T(plus[3]) != v[k]
        end
        println(
            join(
                (
                    first(n),
                    W,
                    middle,
                    positive,
                    turns,
                    shift,
                    forcing,
                    stationary,
                    native,
                    full,
                    r.velocity_residual / eps(T),
                ),
                ",",
            ),
        )
    end
    if !all(iszero, st.fields.B[1]) || !all(iszero, st.fields.B[2])
        return (;
            vals,
            status = :transverse,
            maxB = maximum(a -> maximum(abs, a), st.fields.B),
            Ez = extrema(E),
            vrange = extrema((v .- u) .* positive ./ eps(T)),
            still = count(==(0), v .- u),
            wrong = count(>(0), (v .- u) .* positive),
            rv = r.velocity_residual / eps(T),
            re = r.electric_residual / eps(T),
            rb = r.magnetic_residual / eps(T),
            n = r.newton_iterations,
            l = r.linear_iterations,
        )
    end
    stationary = opposite = resolved = 0
    err = 0.0
    for (j, c) in enumerate(cs)
        vm = T((Float64(u[j]) + v[j]) / 2)
        x = T(mod(Float64(c[3] - 1) + Float64(h / 2) * vm, 3))
        l = floor(Int, x)
        a = Float64(x) - l
        gather(j) = Float64(E[c[1], c[2], mod1(j, 3)])
        force = T(((1 - a) * gather(l + 1) + a * gather(l + 2)) / 2)
        inc = T(h / 2) * inv(mass) * force
        native = (u[j] + inc) + inc
        err = max(err, abs(v[j] - native))
        if native != u[j]
            resolved += 1
            stationary += v[j] == u[j]
            opposite += (v[j] - u[j]) * (native - u[j]) < 0
        end
    end
    if r.velocity_residual != err
        return (; vals, status = :mismatch, err, stored = r.velocity_residual)
    end
    status = stationary > 0 ? :stationary : opposite > 0 ? :reversed : :ok
    @assert status == :ok ||
            implicit_em_diagnostics(st).last_report.velocity_residual == r.velocity_residual
    return (;
        vals,
        status,
        stationary,
        opposite,
        resolved,
        mean = Float64(sum(E) / length(E)),
        rv = err / eps(T),
        re = r.electric_residual / eps(T),
        amp = Float64(maximum(abs, Float64.(E) .+ h .* Float64.(st.fields.J[3])) / eps(T)),
        ledger = Float64(r.delta_kinetic) / length(cs),
        back = r.backtracks,
        it = r.newton_iterations,
    )
end
function sweep(name)
    count = Dict{Symbol,Int}()
    open(name, "w") do io
        for size in (3, 5, 7)
            n = (size, size, 3)
            g = FourierGrid(n, Float32.(n))
            for turns in (1, 2),
                W in (1024.0f0, 2048.0f0, 4096.0f0, 8192.0f0, 16384.0f0),
                mid in (0.5f0, 1.0f0, 2.0f0, 3.0f0),
                positive in (1, -1),
                shift = 0:2,
                forcing in (false, true)

                result = check(g, W, mid, positive, turns, shift, forcing)
                count[result.status] = get(count, result.status, 0) + 1
                println(io, result)
            end
            flush(io)
        end
    end
    @show name count
end
sweep(only(ARGS))
