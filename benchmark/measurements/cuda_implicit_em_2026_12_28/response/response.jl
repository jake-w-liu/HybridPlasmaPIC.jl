using HybridPlasmaPIC
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("CUDA and cuFFT required")
CUDA.allowscalar(false)
@show VERSION Base.pkgversion(CUDA) CUDA.name(CUDA.device()) pathof(HybridPlasmaPIC)
dev(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
device(p::ParticleSet{1,T}) where {T} =
    ParticleSet{1,T}(map(dev, p.x), map(dev, p.v), dev(p.weight), dev(p.id), dev(p.tag), p.q, p.m)
function run(label, T, settings; h = 1 / 8, n = 5, snapshotat = (1, 4, 20))
    particles = ParticleSet{1,T}[]
    f2 = j0 = charge = 0.0
    for (i, (q, m, w, u, active)) in enumerate(settings)
        ps = ParticleSet{1,T}(n; q, m)
        ps.x[1] .= 0:n-1
        ps.v[2] .= u
        ps.weight .= w
        ps.id .= (i - 1) * n .+ (1:n)
        push!(particles, ps)
        charge += Float64(ps.q) * Float64(first(ps.weight))
        if active
            f2 += ps.q^2 * Float64(first(ps.weight)) / ps.m
            j0 += ps.q * Float64(first(ps.weight)) * Float64(first(ps.v[2]))
        end
    end
    omega = sqrt(f2)
    st = init!(
        cuda_implicit_empic(
            (n,),
            (T(n),),
            map(device, particles);
            dt = h,
            c = 2,
            background_charge = -charge,
            mobile = map(last, settings),
        ),
    )
    steps = 0
    println((; label, T, omega, j0, h))
    for j = 1:20
        step!(st)
        steps += st.latest.iterations
        j in snapshotat || continue
        shot = cuda_implicit_em_host_snapshot(st)
        theta = 2j * atan(omega * h / 2)
        e = -j0 / omega * sin(theta)
        errE = maximum(abs, shot.fields.E[2] .- e)
        errV = 0.0
        for (i, s) in enumerate(shot.species)
            q, m, w, u, active = settings[i]
            v =
                Float64(first(particles[i].v[2])) +
                (active ? (q / m) * j0 / f2 * (cos(theta) - 1) : 0.0)
            errV = max(errV, maximum(abs, s.v[2] .- v))
        end
        println((;
            step = j,
            iterations = steps,
            errE = errE / eps(T),
            errV = errV / eps(T),
            gate = st.latest.velocity / eps(T),
            rho = maximum(abs, shot.fields.rho),
        ))
        flush(stdout)
    end
end
for T in (Float64, Float32)
    run(:base, T, [(-1, 1, 1.0, 0.125, true)])
    run(:split, T, [(-1, 1, 0.25, 0.125, true), (-1, 1, 0.75, 0.125, true)])
    run(:fixed, T, [(-1, 1, 1.0, 0.125, true), (1, 1, 1.0, -3.0, false)])
    run(:pair, T, [(-1, 1, 0.5, 0.125, true), (1, 1, 0.5, -0.125, true)])
    run(:net, T, [(-1, 1, 0.5, 1.125, true), (2, 2, 0.25, 0.875, true)])
    run(:different, T, [(-1, 1, 0.5, 0.125, true), (1, 4, 0.5, -0.25, true)])
    run(:mixed, T, [(-1, 1, 0.75, 0.125, true), (1, 3, 0.75, -1 / 24, true)])
    run(
        :wide,
        T,
        [
            (-1, 1, 0.125, 0.125, true),
            (-1, 1, 0.125, 0.125, true),
            (-1, 1, 0.125, 0.125, true),
            (-1, 1, 0.125, 0.125, true),
            (1, 1, 0.25, -0.125, true),
            (1, 1, 0.25, -0.125, true),
        ],
    )
end
function probe_raw()
    T = Float64
    n = 3
    a = 0.05 * 2.0^36
    driver = ParticleSet{1,T}(n; q = 1, m = 2.0^79)
    driver.x[1] .= 0:n-1
    driver.v[2] .= a
    driver.weight .= 1
    E = ntuple(i -> dev(fill(i == 2 ? nextfloat(a) : 0.0, n)), 3)
    st = init!(
        cuda_implicit_empic(
            (n,),
            (T(n),),
            device(driver);
            dt = 1,
            background_charge = -1,
            E,
            max_iterations = 3,
        ),
    )
    e0 = first(cuda_implicit_em_host_snapshot(st).fields.E[2])
    try
        step!(st)
        s = cuda_implicit_em_host_snapshot(st)
        e1 = first(s.fields.E[2])
        j = first(s.fields.J[2])
        jraw = first(s.fields.Jraw[2])
        println((;
            probe = :raw,
            T,
            a,
            e0,
            e1,
            j,
            jraw,
            dc_loss = j - jraw,
            ampere = s.latest.ampere,
            tol = st.configuration.nonlinear_atol,
        ))
    catch err
        println((; probe = :raw, T, err))
    end
end
probe_raw()
