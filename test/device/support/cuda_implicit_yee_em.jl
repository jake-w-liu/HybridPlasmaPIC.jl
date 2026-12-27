# Shared two-sign seam crossing for physical CUDA tests and fresh-process restart.
device(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
resident(ps) = ParticleSet{1,Float64}(
    map(device, ps.x),
    map(device, ps.v),
    device(ps.weight),
    device(ps.id),
    device(ps.tag),
    ps.q,
    ps.m,
)
snapshot(st) = cuda_implicit_yee_em_host_snapshot(st)

function signed_case()
    electrons = ParticleSet{1,Float64}(4; q = -1, m = 1)
    ions = ParticleSet{1,Float64}(2; q = 2, m = 3)
    electrons.x[1] .= (4.48, 2.45, 1.0, 3.2)
    ions.x[1] .= (0.02, 1.51)
    electrons.v[1] .= (0.375, 0.4, -0.25, 0.25)
    ions.v[1] .= (-0.375, -0.25)
    electrons.weight .= (0.25, 0.125, 0.125, 0)
    ions.weight .= (0.1875, 0.0625)
    for ps in (electrons, ions)
        ps.v[2] .= 0.25 .* sin.(ps.x[1] .+ ps.m)
        ps.v[3] .= 0.25 .* cos.(ps.x[1] .- ps.q)
    end
    return [electrons, ions]
end

const N, L, C, H = 9, 4.5, 3.0, 0.25
const E0 = (fill(0.125, N), 0.25 .* sin.(1:N), 0.25 .* cos.(1:N))
const B0 = (fill(0.25, N), 0.125 .* cos.(1:N), -0.125 .* sin.(1:N))

function coupled(people = signed_case(); options...)
    return cuda_implicit_yee_em_stepper(
        (N,),
        (L,),
        map(resident, people);
        c = C,
        dt = H,
        mean_electric_x = 0.125,
        E = map(device, E0),
        B = map(device, B0),
        rtol = 1e-12,
        options...,
    )
end

function fast_case()
    p = signed_case()
    p[1].v[1] .= (5.375, 3.4, -3.25, 0.25)
    p[2].v[1] .= (-4.375, 2.25)
    return p
end

function winding_sample()
    p = signed_case()
    p[1].v[1] .= (48.375, 0.4, -38.25, 0.25)
    p[2].v[1] .= (-44.375, 21.25)
    return p
end

function winding_model(ps = winding_sample(); variable, proper, nodal, limit = 4)
    speed = proper ? 96.0 : C
    mode = proper ? :relativistic : :nonrelativistic
    background = nodal ? device([1 / 32; -1 / 32; zeros(N - 2)]) : 0.0
    return cuda_implicit_yee_em_stepper(
        (N,),
        (L,),
        map(resident, ps);
        dt = H,
        c = speed,
        E = map(device, E0),
        B = map(device, B0),
        mean_electric_x = 1 / 8,
        background_charge = background,
        rtol = 1e-12,
        max_periods = limit,
        kinematics = mode,
        variable_dt = variable,
    )
end
