# Physical CUDA-only reproduction of diagonal symbols. Diagnostics are on snapshots.
using HybridPlasmaPIC, Random
import CUDA
@assert normpath(pathof(HybridPlasmaPIC)) ==
        normpath(joinpath(@__DIR__, "..", "..", "..", "src", "HybridPlasmaPIC.jl"))
@assert VERSION == v"1.13.5" && BLAS.get_num_threads() == Threads.nthreads() == 1
@assert CUDA.functional() && CUDA.cuFFT.functional()
CUDA.allowscalar(false)
println(
    "BACKEND ",
    (;
        version = VERSION,
        cuda = pkgversion(CUDA),
        device = CUDA.name(CUDA.device()),
        source = pathof(HybridPlasmaPIC),
        blas = BLAS.get_num_threads(),
        threads = Threads.nthreads(),
    ),
)
flush(stdout)

resident(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
function setup(::Type{R}, ::Val{D}, P, m; A = amplitude, seed = 0, ppc = 1) where {R,D}
    U = stream(D, P)
    n = ntuple(_ -> m, D)
    ps = ParticleSet{D,R}(ppc * prod(n); q = -1, m = 1)
    fill!(ps.weight, R((8 / m)^D / ppc))
    rng = Xoshiro(seed)
    for (i, I) in enumerate(CartesianIndices(n)), l = 1:ppc
        j = (i - 1) * ppc + l
        for d = 1:D
            offset = seed == 0 ? 0.5 : rand(rng)
            ps.x[d][j] = R((I[d] - 1 + offset) * 8 / m)
        end
        q = A * cospi(sum(d -> Float64(ps.x[d][j]), 1:D) / 4)
        u = ntuple(d -> U[d] + (d <= D ? q : 0.0), 3)
        g = sqrt(1 + sum(abs2, u))
        for d = 1:3
            ps.v[d][j] = R(u[d] / g)
        end
    end
    rows = ParticleSet{D,R}(
        map(resident, ps.x),
        map(resident, ps.v),
        resident(ps.weight),
        resident(ps.id),
        resident(ps.tag),
        ps.q,
        ps.m,
    )
    st = init!(
        cuda_electrostatic_stepper(
            n,
            ntuple(_ -> R(8), D),
            rows;
            dt = R(1 / 128),
            shape = TSC(),
            relativistic_c = 1,
            background_charge = 1,
            charge_sum = :signed_bins,
        ),
    )
    @test st.time == 0 && st.step == 0 && st.fields.rho isa CUDA.CuArray
    return st, ps
end
snap(st) = cuda_electrostatic_host_snapshot(st)

function follow!(st; timing = false)
    samples = NamedTuple[]
    for it = 1:128
        if timing && 10 <= it <= 30
            CUDA.synchronize()
            r = CUDA.@timed step!(st)
            push!(samples, (; us = r.time * 1e6, host = r.cpu_bytes, device = r.gpu_bytes))
        else
            step!(st)
        end
        @assert st.step == it && st.time == it / 128
    end
    if timing
        t, h, g = map(k -> sort(getproperty.(samples, k))[11], (:us, :host, :device))
        println(
            "COST ",
            (; n = st.g.n, T = typeof(st.time), t, h, g, raw = sizeof(st.raw), samples),
        )
    end
    s = snap(st)
    @test s.phase == :synchronized_proper_integer && s.schema == 5 && s.time == 1 && s.step == 128
    return s
end

# Validate all sheet members, keeping the projection of their means for the tangent.
function compare_sheet(R, ::Val{D}, P, m, A, model; timing = false) where {D}
    st, ps = setup(R, Val(D), P, m; A)
    @test all(iszero, snap(st).fields.rho)
    result = follow!(st; timing)
    U = stream(D, P)
    row = only(result.species)
    u = only(result.proper)
    n = ntuple(_ -> m, D)
    x = zeros(D, m)
    v = zeros(3, m)
    q = zeros(m)
    errors = zeros(3)
    pdrift = zeros(3)
    for (i, I) in enumerate(CartesianIndices(n))
        j = mod(sum(Tuple(I)) - D, m) + 1
        for d = 1:D
            diff = Float64(row.x[d][i]) - ps.x[d][i]
            dx = diff - 8round(diff / 8)
            errors[1] = max(errors[1], abs(dx - model.x[d, j]))
            x[d, j] += dx / (m^(D - 1))
        end
        for d = 1:3
            qactual = Float64(u[d][i]) - U[d]
            vactual = Float64(row.v[d][i])
            errors[2] = max(errors[2], abs(vactual - model.v[d, j]))
            errors[3] = max(errors[3], abs(qactual - (d <= D ? model.q[j] : 0.0)))
            pdrift[d] += qactual / prod(n)
            v[d, j] += vactual / (m^(D - 1))
            d == 1 && (q[j] += qactual / (m^(D - 1)))
        end
    end
    errors ./= abs(A)
    println("EXACT ", (; R, D, P, m, A, errors, pdrift))
    @test maximum(errors) < (R === Float32 ? 6e-5 : 1e-9)
    return (; x, v, q)
end

function validate_finite(models)
    for D = 1:3, P in (false, true), m in (8, 16, 32), R in (Float32, Float64)
        compare_sheet(R, Val(D), P, m, amplitude, models[(D, P, m)]; timing = D == 3 && P)
        flush(stdout)
    end
end

function validate_tangent()
    # Most deviant mesh rows and stationary transverse 1D case.
    for (D, P) in ((1, false), (1, true), (3, false), (3, true)),
        m in (8, 16),
        a in (2.0^-14, 2.0^-15)

        l, r = map((a, -a)) do A
            compare_sheet(Float64, Val(D), P, m, A, modes(D, P, m, 128, A))
        end
        response = first_variation(l, r, D, m, a)
        e = maximum(abs, response - tangent(D, P, m, 128))
        @test e < 1e-4
        wrong = map((:sign, :mass, :gather)) do opt
            maximum(abs, response - tangent(D, P, m, 128, opt))
        end
        @test all(>(1e-4), wrong)
        println("TANGENT ", (; D, P, m, a, e, wrong, response))
        flush(stdout)
    end
end

# Additional random-loading study. The cold-sheet gates above remain deterministic.
function fieldmode(s)
    n = size(s.fields.rho)
    D = length(n)
    rho = 0.0im
    E = 0.0im
    for I in CartesianIndices(n)
        z = cispi(-2 * (sum(Tuple(I)) - D) / n[1]) / prod(n)
        rho += z * s.fields.rho[I]
        E += z * s.fields.E[1][I]
    end
    residual = abs(E + im * rho / (D * k0))
    @test residual < 1e-12
    return (; rho, E, residual)
end

function variation(a)
    center = sum(a) / length(a)
    return sqrt(sum(z -> abs2(z - center), a) / (length(a) - 1))
end
function samplingfit(data)
    n = size(data, 1)
    e = [variation(data[:, j]) for j in axes(data, 2)]
    slope = log2(e[1] / e[end]) / 4
    leave = map(1:n) do i
        keep = setdiff(1:n, i)
        log2(variation(data[keep, 1]) / variation(data[keep, end])) / 4
    end
    se = variation(leave) * (n - 1) / sqrt(n)
    return (; rms = e, slope, se)
end
function noise()
    m = 8
    D = 3
    a = 1 - cospi(2 / m)
    g = 1 - a / 2 + a^2 / 30
    predicted = [sqrt((g^D - sinc(1 / m)^(8D)) / (m^D * ppc)) for ppc in (1, 4, 16)]
    open(joinpath(logdir, "noise.csv"), "w") do io
        println(
            io,
            "seed,ppc,real_rho0,imag_rho0,real_rho1,imag_rho1,real_E0,imag_E0,real_E1,imag_E1,residual0,residual1",
        )
        for origin in (2000, 3000)
            raw = zeros(ComplexF64, 32, 3, 2)
            residual = 0.0
            for (k, ppc) in enumerate((1, 4, 16))
                for i = 1:32
                    seed = origin + i
                    st, _ = setup(Float64, Val(3), true, m; seed, ppc)
                    init = fieldmode(snap(st))
                    final = fieldmode(follow!(st))
                    residual = max(residual, init.residual, final.residual)
                    raw[i, k, 1] = init.rho
                    raw[i, k, 2] = final.rho
                    println(
                        io,
                        join(
                            (
                                seed,
                                ppc,
                                reim(init.rho)...,
                                reim(final.rho)...,
                                reim(init.E)...,
                                reim(final.E)...,
                                init.residual,
                                final.residual,
                            ),
                            ",",
                        ),
                    )
                end
                flush(io)
            end
            initial = samplingfit(raw[:, :, 1])
            final = samplingfit(raw[:, :, 2])
            println(
                "NOISE ",
                (; origin, predicted, initial, ratio = initial.rms ./ predicted, final, residual),
            )
            flush(stdout)
        end
    end
end
