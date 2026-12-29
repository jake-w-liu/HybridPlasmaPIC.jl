# Independent line sums of the odd Fourier differentiation matrix.
function line_weights(n)
    setprecision(192) do
        [
            Float64(
                -4big(pi) / n^2 *
                sum(k -> k * sinpi(2big(k) * r / n), 1:((n-1)÷2); init = big(0.0)),
            ) for r = 0:n-1
        ]
    end
end
function field_tensor(T, n::NTuple{D}, b, pulse) where {D}
    ps = ParticleSet{D,T}(prod(n))
    for (i, I) in enumerate(CartesianIndices(n))
        for d = 1:D
            ps.x[d][i] = I[d] - 1
        end
        ps.id[i] = i
        ps.weight[i] =
            pulse ? (iseven(I[2]) ? T(1 / 2) : I[1] == 1 ? nextfloat(one(T)) : one(T)) :
            T(1 + mod(sum(d -> d * I[d], 1:D), 7) / 16)
    end
    B = map(x -> gpu(fill(T(x), n)), b)
    coeffs = pulse ? (zero(T), maxintfloat(T) / 2) : (T(0.25), T(0.125))
    model = HybridModel(CGLElectrons{T}(coeffs...))
    make(p) = cuda_hybrid_stepper(n, T.(n), model, to_device(p); dt = T(1 / 1024), B, shape = NGP())
    st = init!(make(ps))
    s = cuda_hybrid_host_snapshot(st)
    f = s.fields
    @test f.n == reshape(ps.weight, n)
    @test all(a -> all(iszero, a), f.J)
    amp = Float64.(s.gyrotropic.fields.parallel)
    pp = Float64.(f.pe)
    mag = Float64.(s.gyrotropic.fields.magnitude)
    @test maximum(abs, amp .- Float64(coeffs[2]) .* Float64.(f.n) .^ 3 ./ mag .^ 2) <=
          4eps(T) * maximum(abs, amp)
    @test maximum(abs, pp .- Float64(coeffs[1]) .* Float64.(f.n) .* mag) <=
          4eps(T) * maximum(abs, pp)
    errs = Float64[]
    for row = 1:3
        grad = zeros(n)
        for col = 1:D
            A = (amp .- pp) .* b[row] .* b[col] ./ mag .^ 2
            row == col && (A .+= pp)
            W = line_weights(n[col])
            for I in CartesianIndices(n)
                ref = A[CartesianIndex(Base.setindex(Tuple(I), 1, col))]
                grad[I] += sum(
                    j ->
                        W[1+mod(I[col] - j, n[col])] *
                        (A[CartesianIndex(Base.setindex(Tuple(I), j, col))] - ref),
                    1:n[col],
                )
            end
        end
        scale = max(1, maximum(abs, grad))
        err = maximum(abs, f.gradp[row] .- grad)
        push!(errs, err)
        @test err <= 256eps(T) * scale
        @test maximum(abs, f.E[row] .+ grad ./ f.n) <= 512eps(T) * scale
        pulse && row == 1 && @test maximum(abs, grad) > 2.9
    end
    println("CGL line sum ", (; T, n, b, pulse, errs))
    if !pulse && D == 3 && b == (1, 2, 3)
        step!(st)
        saved = cuda_hybrid_host_snapshot(st)
        mktempdir() do dir
            save_checkpoint(joinpath(dir, "raw"), st)
            expected = cuda_hybrid_host_snapshot(step!(st))
            dest = make(ParticleSet{D,T}(1))
            load_checkpoint!(dest, joinpath(dir, "raw"))
            @test isequal(cuda_hybrid_host_snapshot(dest), saved)
            @test isequal(cuda_hybrid_host_snapshot(step!(dest)), expected)
        end
    end
    flush(stdout)
end
@testset "Tensor pressure dense line oracle" begin
    for T in (Float32, Float64)
        field_tensor(T, (53, 7), (1, 0, 0), true)
        field_tensor(T, (7, 5), (1, 1, 0), false)
        field_tensor(T, (7, 5, 4), (1, 2, 3), false)
        field_tensor(T, (7, 5, 4), (1 / 16, 1, 1 / 32), false)
    end
end

function es_mode(T, n::NTuple{D}, sum_policy) where {D}
    dx = ntuple(d -> (1, 1 / 2, 2)[d], D)
    k = ntuple(d -> 2pi * (2, -1, 1)[d] / (n[d] * dx[d]), D)
    L = T.(n .* dx)
    p = ParticleSet{D,T}(prod(n))
    E = ntuple(_ -> zeros(n), 3)
    rho = zeros(T, n)
    for (i, I) in enumerate(CartesianIndices(n))
        theta = sum(d -> k[d] * dx[d] * (I[d] - 1), 1:D)
        for d = 1:D
            p.x[d][i] = T((I[d] - 1 + 1 / 4) * dx[d])
            E[d][I] = k[d] / sum(abs2, k) * sin(theta) / 8
        end
        p.id[i] = i
        p.weight[i] = T((1 + cos(theta) / 8) * prod(dx))
        rho[I] = T(p.weight[i] / prod(dx) - 1)
    end
    st = init!(
        cuda_electrostatic_stepper(
            n,
            L,
            to_device(p);
            dt = T(1 / 512),
            shape = NGP(),
            background_charge = -1,
            charge_sum = sum_policy,
        ),
    )
    s = cuda_electrostatic_host_snapshot(st)
    @test s.fields.rho == rho
    for d = 1:3
        @test maximum(abs, s.fields.E[d] .- E[d]) < 8eps(T)
    end
    for _ = 1:3
        step!(st)
    end
    f() = step!(st)
    f()
    GC.gc(true)
    CUDA.synchronize()
    mem0 = CUDA.used_memory()
    runs = [@timed(f()) for _ = 1:21]
    CUDA.synchronize()
    mem1 = CUDA.used_memory()
    t = cuda_electrostatic_host_snapshot(st)
    @test t.fields.rho == s.fields.rho
    @test t.fields.E == s.fields.E
    @test t.step == 25 && t.time == T(25 / 512)
    gpu_bytes = CUDA.@allocated f()
    for d = 1:D
        v = only(t.species).v[d]
        x = only(t.species).x[d]
        @test maximum(abs, v .- vec(E[d]) .* t.time) < 8eps(T)
        # Follow the discrete Verlet map in rationals, rounding only at
        # the documented storage points. Preserve the displacement lost
        # in the sum separately to check the continuum comparison.
        Q = Rational{BigInt}
        rounderrors = zeros(Float64, length(x))
        for i in eachindex(x)
            q = Q(p.x[d][i])
            continuous = q
            u = zero(T)
            kick = Q(s.fields.E[d][i]) / 1024
            for _ = 1:t.step
                u = T(Q(u) + kick)
                shift = Q(u) / 512
                continuous += shift
                q += shift
                T === Float64 && (q = Q(T(q)))
                u = T(Q(u) + kick)
            end
            @test T(q) == x[i]
            @test u == v[i]
            rounderrors[i] = Float64(Q(x[i]) - continuous)
        end
        error = x .- p.x[d] .- vec(E[d]) .* (t.time^2 / 2)
        corrected = error .- rounderrors
        println(
            "position discrete ",
            (;
                T,
                d,
                actual = maximum(abs, error),
                roundoff = maximum(abs, rounderrors),
                corrected = maximum(abs, corrected),
            ),
        )
        @test maximum(abs, corrected) < 16eps(T)

        @test abs(sum(Float64.(p.weight) .* v)) < 8eps(T) * prod(n)
    end
    println(
        "ES harmonic ",
        (;
            T,
            n,
            sum_policy,
            steps = t.step,
            mem0,
            mem1,
            gpu_bytes,
            seconds = sort(getproperty.(runs, :time))[11],
            bytes = sort(getproperty.(runs, :bytes))[11],
        ),
    )
    flush(stdout)
end
@testset "Oblique electrostatic NGP mode and two kicks" begin
    es_mode(Float32, (13, 7, 5), :signed_bins)
    es_mode(Float64, (13, 7), nothing)
end
function resource_check(T, np)
    g = FourierGrid((257,), (T(257),))
    p = ParticleSet{1,T}(np)
    p.x[1] .= T[mod(i, 257) + (mod(i, 32) / 32) for i = 1:np]
    p.id .= eachindex(p.id)
    row = to_device(p)
    values = gpu(ones(T, np))
    out = gpu(zeros(T, np))
    rho = gpu(zeros(T, 257))
    field = gpu(ones(T, 257))
    function task()
        deposit_scalar!(rho, row, values, g, CIC())
        gather_scalar!(out, field, row, g, CIC())
    end
    task()
    task()
    gpu_bytes = CUDA.@allocated task()
    t = [@timed(task()) for _ = 1:17]
    @test all(isone, Array(out))
    @test sum(Float64, Array(rho)) == np
    println(
        "public CIC cost ",
        (;
            T,
            np,
            gpu_bytes,
            seconds = sort(getproperty.(t, :time))[9],
            bytes = sort(getproperty.(t, :bytes))[9],
        ),
    )
    flush(stdout)
end
@testset "Synchronized gather and scatter footprints" begin
    for T in (Float32, Float64), np in (257, 4112)
        resource_check(T, np)
    end
end
