include("begin.jl")
function recoil(::Type{T}) where {T}
    # A normalized beam co-moving with the impact gas. Elastic partners differ only along z.
    mp, u, s =
        T === Float32 ? (T(65536), T(4144 / 4096), T(2.0^-10)) :
        (T(1e10), T(4106 / 4096), T(2.0^-25))
    mn = one(T)
    gas = (zero(T), u, s)
    beam = (zero(T), u, zero(T))
    depth = T(64)
    sigma = depth / eps(T)
    elastic_rate = depth / s
    Eiz = mp * (eps(T) / 2)^2 / 2
    exact_bound = 2Q(mn) * Q(s) / (Q(mn) + Q(mp))
    @assert Q(mp) * exact_bound^2 / 2 < Q(Eiz)
    @assert exact_bound < Q(eps(T)) / 2
    g = FourierGrid((5,), (one(T),))
    ps = pair(g, 1; me = mp, mi = 2mp, weight = 1, speed = 0, charge = false)
    ps[1].v[2][1] = u
    ps[2].v[2][1] = u
    plain = deepcopy(ps[1])
    rr = Xoshiro(42)
    collide_neutral_mcc!(plain, 1; nσ = elastic_rate, T_n = 0, m_n = mn, u_n = gas, rng = rr)
    out = map(only, plain.v)
    energy = Q(mp) * sum(abs2, map(-, map(Q, out), map(Q, beam))) / 2
    @show T u s mp mn out (out[2] - u) / eps(T) Float64(exact_bound / eps(T)) Float64(energy / Eiz) Float64(
        Q(mp) * exact_bound^2 / (2Q(Eiz)),
    )
    elastic = (nσ = elastic_rate, mass = mn, velocity = gas, rng = Xoshiro(42))
    st = IonizingElectrostaticPIC(
        g,
        ps;
        neutral_inventory = 1,
        neutral_velocity = beam,
        cross_section = sigma,
        E_iz = Eiz,
        rng = Xoshiro(127),
        elastic_neutral = elastic,
    )
    init!(st, ps)
    step!(st, ps, 1)
    d = electrostatic_diagnostics(st, ps)
    @show d.last_ionization.events d.neutral_remaining d.nextid st.elastic.last.bath_momentum[2] st.rng ==
                                                                                                 Xoshiro(
        127,
    )
    @assert st.elastic.rng == rr
    save_checkpoint(joinpath(TMP, "recoil.bin"), st, ps)
    envcheck()
end
for T in (Float32, Float64)
    @time recoil(T)
end
