function splinelocal(order, r)
    s = abs(r)
    if order == 1
        return max(1 - s, 0)
    elseif order == 2
        return s < 0.5 ? 3 / 4 - s * s : max(1.5 - s, 0)^2 / 2
    else
        return s < 1 ? (4 - 6s * s + 3s^3) / 6 : max(2 - s, 0)^3 / 6
    end
end
function weights(order, n, dx, p)
    return [
        prod(
            d -> sum(l -> splinelocal(order, p[j, d] / dx[d] - (I[d] - 1 + l * n[d])), -1:1),
            eachindex(n),
        ) for I in collect(CartesianIndices(n))[:], j = 1:size(p, 1)
    ]
end
function direct(n, L)
    cells = collect(CartesianIndices(n))[:]
    derivative(k) =
        if k > length(n)
            zeros(prod(n), prod(n))
        else
            [
                -4π / (L[k] * n[k]) *
                sum(m -> m * sinpi(2m * (I[k] - J[k]) / n[k]), 1:n[k]÷2) *
                all(d -> d == k || I[d] == J[d], eachindex(n)) for I in cells, J in cells
            ]
        end
    X, Y, Z = map(derivative, 1:3)
    O = zero(X)
    div = hcat(X, Y, Z)
    curl = [O -Z Y; Z O -X; -Y X O]
    L0 = pinv(div)
    P = I - L0 * div
    return (; div, curl, L0, P)
end
vec64(fields) = Float64.(vcat(vec.(fields)...))
function control(n, T, order, variable; n_sub = 1)
    D = length(n)
    N = prod(n)
    dx = ntuple(i -> T((3 + i) / 4), D)
    L = n .* dx
    vol = Float64(prod(dx))
    c = 1.25
    p = ParticleSet{D,T}(6; q = -0.75, m = 1.25)
    for i in eachindex(p.weight)
        p.weight[i] = vol * (i + 2) / 32
        for d = 1:D
            p.x[d][i] = (i == 1 ? 1 / 4096 : mod(i * (2d + 1) / 8, n[d])) * dx[d]
        end
        for d = 1:3
            p.v[d][i] = T(cos(3i + 2d) / 8)
        end
    end
    f = deepcopy(p)
    f.q = -p.q
    for i in eachindex(f.weight), d = 1:D
        f.x[d][i] = mod(f.x[d][i] + 1 / 4, L[d])
    end
    e = ntuple(k -> reshape(T[sin(0.25i + k) / 64 for i = 1:N], n), 3)
    b = ntuple(k -> reshape(T[cos(0.375i - k) / 32 for i = 1:N], n), 3)
    initdt = T(1 / 16)
    constructor() = cuda_implicit_empic(
        n,
        L,
        [dev(p), dev(f)];
        dt = initdt,
        variable_dt = variable,
        n_sub,
        c,
        E = map(dev, e),
        B = map(dev, b),
        shape = (CIC(), TSC(), PCS())[order],
        mobile = (true, false),
    )
    st = init!(constructor())
    x0 = snapshot(st)
    op = direct(n, L)
    U = vec64(p.v)
    w = Float64.(p.weight)
    X = Float64.(hcat(p.x...))
    F = Float64.(hcat(f.x...))
    q = Float64(p.q)
    mass = Float64(p.m)
    rfix = -q / vol * weights(order, n, dx, F) * w
    R = q / vol * weights(order, n, dx, X) * w + rfix
    E = op.P * vec64(e) + op.L0 * R
    B = op.P * vec64(b)
    err(a, b) = maximum(abs, a - b) / eps(T)
    liminit =
        max(err(vec64(x0.fields.E), E), err(vec64(x0.fields.B), B), err(vec(x0.fields.rho), R))
    @test liminit < 16
    history = variable ? T[1/16, 3/64, 5/64] : fill(initdt, 3)
    lims = zeros(7)
    clock = zero(T)
    for (j, hsmall) in enumerate(history)
        h = Float64(hsmall / n_sub)
        for _ = 1:n_sub
            clock += hsmall / n_sub
        end
        step!(st; dt = hsmall)
        a = snapshot(st)
        @test a.step == j && a.time === clock
        @test isequal(a.species[2], x0.species[2])
        if n_sub == 1
            @test variable ? a.interval.dt === hsmall : a.schema === 4
        else
            @test a.interval.dt === hsmall && a.schema === (variable ? 6 : 5)
        end
        # Use the physical opening as data for each independently solved step.
        u = reshape(vec64(a.opening.species[1].v), :, 3)
        X = Float64.(hcat(a.opening.species[1].x...)) + hcat(a.opening.offsets[1]...)
        E = vec64(a.opening.fields.E)
        B = vec64(a.opening.fields.B)
        R = vec(Float64.(a.opening.fields.rho))
        z = u
        unit = Matrix{Float64}(I, 3N, 3N)
        faraday = (h / 2) * op.curl
        ampere = (-h * c * c / 2) * op.curl
        M = lu(vcat(hcat(unit, ampere), hcat(faraday, unit)))
        @test size(M) == (6N, 6N)
        for k = 1:32
            mid = (u + z) / 2
            xmid = mod.(X .+ h / 2 * mid[:, 1:D], collect(L)')
            x1 = mod.(X .+ h * mid[:, 1:D], collect(L)')
            W = weights(order, n, dx, xmid)
            r1 = q / vol * weights(order, n, dx, x1) * w + rfix
            raw = vec(q / vol * W * (mid .* w))
            J = raw - op.L0 * (op.div * raw + (r1 - R) / h)
            field = M \ [E + h * c * c / 2 * op.curl * B - h * J; B - h / 2 * op.curl * E]
            e1, b1 = field[1:3N], field[3N+1:end]
            Em = (E + e1) / 2
            Bm = (B + b1) / 2
            eg = W' * reshape(Em, N, 3)
            bg = W' * reshape(Bm, N, 3)
            pred = similar(z)
            α = q * h / (2mass)
            for i in axes(pred, 1)
                bx, by, bz = bg[i, :]
                C = [0 bz -by; -bz 0 bx; by -bx 0]
                pred[i, :] = 2 * ((I - α * C) \ (u[i, :] + α * eg[i, :])) - u[i, :]
            end
            if maximum(abs, z - pred) < 4eps(Float64)
                pos = Float64.(hcat(a.species[1].x...)) + hcat(a.offsets[1]...)
                ds = pos - x1
                pe = maximum(abs, ds .- round.(ds ./ collect(L)') .* collect(L)') / eps(T)
                work = Float64.(a.latest.work)
                expect = [
                    mass / 2 * sum(w .* (z .- u) .* (z .+ u)),
                    q * h * sum(w .* mid .* eg),
                    h * vol * dot(raw, Em),
                    h * vol * dot(J, Em),
                    vol / 2 * (dot(e1 - E, e1 + E) + c * c * dot(b1 - B, b1 + B)),
                ]
                lims =
                    max.(
                        lims,
                        [
                            err(vec64(a.species[1].v), vec(z)),
                            pe,
                            err(vec64(a.fields.E), e1),
                            err(vec64(a.fields.B), b1),
                            err(vec64(a.fields.Jraw), raw),
                            h * err(vec64(a.fields.J), J),
                            err(collect(work), expect),
                        ],
                    )
                @test maximum(lims) < 96
                @test all(i -> sign(expect[i]) == sign(work[i]), 1:5)
                @test sum(cuda_implicit_em_host_diagnostics(st).defects) ==
                      a.latest.work[1] + a.latest.work[5]
                break
            end
            k == 32 && error("Reference fixed point unresolved")
            z = pred
        end
    end
    mktempdir(@__DIR__) do dir
        raw = joinpath(dir, "ok")
        save_checkpoint(raw, st)
        prior = snapshot(st)
        clone = load_checkpoint!(constructor(), raw)
        @test isequal(snapshot(clone), prior)
        @test isequal(snapshot(step!(clone)), snapshot(step!(st)))
        data = snapshot(clone)
        for key in (:Jraw, :J)
            obj = deepcopy(prior)
            a = getproperty(obj.fields, key)[1]
            a[1] = nextfloat(a[1])
            serialize(raw, obj)
            @test_throws ArgumentError load_checkpoint!(clone, raw)
            @test isequal(snapshot(clone), data)
        end
        old = (st.busy[], CUDA.stream(), CUDA.context())
        @test_throws ArgumentError step!(st; dt = -initdt)
        @test old == (st.busy[], CUDA.stream(), CUDA.context())
        @test isequal(snapshot(step!(st; dt = 0)), data)
    end
    println((; n, T, order, variable, n_sub, liminit, lims))
    flush(stdout)
end
@testset "Independent matrix solve and midpoint gathers" begin
    for T in (Float64, Float32),
        (order, n) in enumerate(((5,), (5, 3), (5, 3, 3))),
        variable in (false, true)

        @testset "coupled $n $T $variable" begin
            control(n, T, order, variable)
        end
    end
end
