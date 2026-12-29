using HybridPlasmaPIC, LinearAlgebra
import CUDA
const X = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
@show VERSION pathof(HybridPlasmaPIC) pathof(X) pkgversion(CUDA) BLAS.get_num_threads() Threads.nthreads()
@assert realpath(pathof(HybridPlasmaPIC)) == realpath(joinpath(pwd(), "src", "HybridPlasmaPIC.jl"))
@assert VERSION >= v"1.13" && CUDA.functional() && CUDA.cuFFT.functional()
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
function test_es()
    for tol in (1e-20, 1e-15)
        n = 8
        dx = 17 / 16
        w = (1 + 8eps()) * 2 * dx
        rows = [ParticleSet{1,Float64}(n; q, m = 1) for q in (-1, 1)]
        for (s, p) in enumerate(rows)
            p.x[1] .= (0:n-1) .* dx
            p.weight .= [mod1(i, 2) == s ? w : 0 for i = 1:n]
        end
        st = cuda_implicit_electrostatic_stepper(
            n,
            n * dx,
            resident.(rows);
            dt = 1,
            atol = tol,
            rtol = tol,
        )
        try
            init!(st)
            a = cuda_implicit_electrostatic_host_snapshot(step!(st))
            Q = Rational{BigInt}
            defect = maximum(
                i -> abs(
                    Q(a.fields.Ex[i]) - Q(a.fields.Ex[mod1(i - 1, n)]) - Q(dx) * Q(a.fields.rho[i]),
                ),
                1:n,
            )
            println(
                "ES ",
                (;
                    tol,
                    defect = Float64(defect),
                    limit = tol + tol * dx * abs(a.fields.rho[1]),
                    report = a.latest.gauss,
                    a.fields,
                ),
            )
            path = tempname()
            save_checkpoint(path, st)
            load_checkpoint!(st, path)
            @assert isequal(a, cuda_implicit_electrostatic_host_snapshot(st))
            println("ES restart passed")
        catch e
            e isa ArgumentError || rethrow()
            println("ES tol=", tol, " rejected ", e)
        end
        flush(stdout)
    end
end
function stream(speed, amplitude; sign = 1, variable_dt = false, n = 9, dx = 1 / 32)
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
function centered(J; n = length(J), dx = 1 / 32)
    [
        sum(1:n) do j
            k = i - j
            iszero(k) && return 0.0
            (J[j] - J[i]) * pi * (-1)^abs(k) / (n * dx * sinpi(k / n))
        end for i = 1:n
    ]
end
function trial(speed, amp; kwargs...)
    st = stream(speed, amp; kwargs...)
    accepted = false
    try
        step!(st)
        accepted = true
    catch e
        e isa ArgumentError && occursin("constraint residual", e.msg) || rethrow()
    end
    f = accepted ? st.fields : st.candidate
    o = accepted ? st.opening : st.fields
    X._ces_scope(st) do
        J = Array(f.J[1])
        E = Array(f.E[1])
        rho = Array(f.rho)
        delta = rho .- Array(o.rho)
        r = maximum(abs, delta + centered(J)) / eps()
        g = maximum(abs, rho - centered(E)) / eps()
        e = maximum(
            abs.(Rational{BigInt}.(E) .- Rational{BigInt}.(Array(o.E[1])) .+ Rational{BigInt}.(J)),
        )
        fill!(st.status, 0)
        X._cpem_check!(st, st.fourier, o, f, 1.0, 1.0)
        raw = collect(reinterpret(Float64, Array(st.status)))[4:9] ./ eps()
        fill!(st.status, 0)
        X._cpem_check!(st, st.fourier, o, f, 1.0, nothing)
        centered_status = collect(reinterpret(Float64, Array(st.status)))[4:9] ./ eps()
        verdict = max(r, g) <= 256 && Float64(e) <= 64eps()
        if verdict != accepted || amp == 96256
            println((;
                speed,
                amp,
                accepted,
                r,
                g,
                e = Float64(e) / eps(),
                raw,
                centered_status,
                J = (J .- J[1]) ./ eps(),
            ))
            flush(stdout)
        end
        return verdict != accepted
    end
end
function test_em()
    cases = 0
    fails = 0
    for speed in (18.0, 9.0, 4.5, 36.0, 2.25)
        for amp in
            (96256, 6248, 21480, 21608, 1256, 1896, 2024, 8040, 13288, 36712, 1000:128:33000...)
            fails += trial(speed, amp)
            cases += 1
            fails >= 10 && break
        end
        fails >= 10 && break
        GC.gc(true)
        CUDA.reclaim()
    end
    println((; cases, fails))
    @assert cases == 1305 && iszero(fails)
end
test_es()
test_em()
