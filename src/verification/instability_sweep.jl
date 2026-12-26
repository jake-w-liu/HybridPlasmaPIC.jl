# instability_sweep.jl — driven kinetic-instability runners (Phase-1 physics that
# reuses the hybrid PIC engine: no new solver, only an initial-condition + a growth
# diagnostic). Analogous to shock_sweep.jl for shocks.

"""
    firehose_growth(; vth_par, vth_perp, β_e=1.0, N=128, Lx=25.6, nppc=200,
                      η=0.001, dt=0.02, nsteps=1600, NB=2, seed=1)

Drive the **parallel firehose instability** in the hybrid model and return the
transverse magnetic-fluctuation energy it produces. A uniform background field
`B₀ = x̂` is seeded with an anisotropic bi-Maxwellian ion distribution
(`vth_par` along B₀, `vth_perp` across); the fluid electrons are isotropic, so the
firehose threshold is set by the ions alone:

    unstable  ⇔  β_∥ − β_⊥ > 2  ⇔  T_∥ − T_⊥ > B₀²  ⇔  vth_par² − vth_perp² > 1
    (n₀ = 1, B₀ = 1, μ₀ = 1)

Above threshold the transverse field `δB_⊥ = (B_y, B_z)` grows exponentially; below
it, it stays at the particle-noise floor. Returns `(; wperp_max, wperp_final, wB0,
ratio_max, anisotropy, unstable_theory, nsamples)` where `ratio_max = wperp_max/wB0`
is the peak transverse energy as a fraction of the background magnetic energy.
"""
function firehose_growth(;
    vth_par::Real,
    vth_perp::Real,
    β_e::Real = 1.0,
    N::Integer = 128,
    Lx::Real = 25.6,
    nppc::Integer = 200,
    η::Real = 0.001,
    dt::Real = 0.02,
    nsteps::Integer = 1600,
    NB::Integer = 2,
    seed::Integer = 1,
)
    T = Float64
    N >= 8 || throw(ArgumentError("N must be ≥ 8"))
    nppc >= 1 || throw(ArgumentError("nppc must be positive"))
    nsteps >= 1 || throw(ArgumentError("nsteps must be ≥ 1"))
    NB >= 1 || throw(ArgumentError("NB must be ≥ 1"))
    vpar = _require_finite_positive_real("vth_par", vth_par, T)
    vperp = _require_finite_positive_real("vth_perp", vth_perp, T)
    LxT = _require_finite_positive_real("Lx", Lx, T)
    βeT = _require_finite_nonnegative_real("β_e", β_e, T)
    dtT = _require_finite_positive_real("dt", dt, T)

    g = FourierGrid((Int(N),), (LxT,))
    dx = g.dx[1]
    # whistler CFL on the RK4 B-subcycle (d_i = 1): reject an unstable dt up front
    Kmax = T(π) / dx
    ω_w = T(0.5) * (sqrt(Kmax^4 + 4Kmax^2) + Kmax^2)
    dt_cfl = T(0.9) * Int(NB) * T(2.8) / ω_w
    dtT <= dt_cfl || throw(
        ArgumentError(
            "dt=$dt exceeds the whistler-CFL limit $(round(dt_cfl, sigdigits = 3)) at " *
            "N=$N (dx=$(round(dx, sigdigits = 3))); reduce dt or NB",
        ),
    )

    Te = βeT / 2                                   # β_e = 2 Te (n=1, B=1)
    model = HybridModel(IsothermalElectrons(Te); η = η)
    Np = Int(nppc) * Int(N)
    st = HybridStepper(g, model, CIC(), Np)
    ps = ParticleSet{1,T}(Np)
    rng = MersenneTwister(Int(seed))
    load_uniform!(ps, rng, (zero(T),), (LxT,))
    load_maxwellian!(ps, rng, (zero(T), zero(T), zero(T)), (vpar, vperp, vperp))
    set_density_weight!(ps, one(T), g)
    fill!(st.fields.B[1], one(T))                  # B₀ = x̂
    fill!(st.fields.B[2], zero(T))
    fill!(st.fields.B[3], zero(T))
    init!(st, ps)

    wB0 = T(0.5) * LxT                             # ½ B₀² Lx (background magnetic energy, 1-D)
    wperp() = T(0.5) * (sum(abs2, st.fields.B[2]) + sum(abs2, st.fields.B[3])) * dx
    wmax = wperp()
    wfin = wmax
    ok = 0
    for s = 1:Int(nsteps)
        step!(st, ps, dtT; NB = Int(NB))
        all(isfinite, st.fields.B[2]) && all(isfinite, st.fields.B[3]) || break
        wfin = wperp()
        wmax = max(wmax, wfin)
        ok += 1
    end
    return (;
        wperp_max = wmax,
        wperp_final = wfin,
        wB0 = wB0,
        ratio_max = wmax / wB0,
        anisotropy = vpar^2 - vperp^2,
        unstable_theory = (vpar^2 - vperp^2) > one(T),
        nsamples = ok,
    )
end

"""
    ion_cyclotron_growth(; vth_par, vth_perp, kwargs...)

Drive the **electromagnetic ion-cyclotron (EMIC) anisotropy instability** — the
`T_⊥ > T_∥` counterpart of the firehose (same parallel bi-Maxwellian run and
transverse-δB diagnostic, opposite anisotropy). Reuses [`firehose_growth`] for the
run and adds the EMIC threshold: with anisotropy `A = T_⊥/T_∥ − 1` and `β_∥ = 2T_∥`,
the plasma is EMIC-unstable when `A > 0.43 / β_∥^0.43` (Gary 1993 marginal-stability
fit). Returns `(; wperp_max, wperp_final, wB0, ratio_max, T_anisotropy, beta_par,
unstable_theory, nsamples)`.
"""
function ion_cyclotron_growth(; vth_par::Real, vth_perp::Real, kwargs...)
    r = firehose_growth(; vth_par = vth_par, vth_perp = vth_perp, kwargs...)
    T = Float64
    β_par = 2 * T(vth_par)^2                              # β_∥ = 2 T_∥ (n=1, B=1)
    A = (T(vth_perp) / T(vth_par))^2 - 1                  # T_⊥/T_∥ − 1
    A_c = 0.43 / β_par^T(0.43)                            # Gary 1993 EMIC threshold
    return (;
        r.wperp_max,
        r.wperp_final,
        r.wB0,
        r.ratio_max,
        T_anisotropy = A + 1,
        beta_par = β_par,
        unstable_theory = A > A_c,
        r.nsamples,
    )
end

"""
    weibel_growth(; u0, vth=0.1, N=(8,96), L=(4π,12π), nppc=50, c=3.0,
                    dt=0.05, nsteps=600, seed=1)

Drive the **Weibel / current-filamentation instability** in the full electromagnetic
PIC model (kinetic electrons + immobile neutralizing ion background `+n₀`). Two
counter-streaming cold electron beams `±u₀ x̂` carry the free energy — an effective
velocity-space anisotropy `⟨vₓ²⟩ = u₀² + vth² > vth² = ⟨v_y²⟩` — and the unstable
wavevector is `k ∥ ŷ` (⊥ the streaming), so the out-of-plane field `B_z(y)` grows from
particle shot noise. The full-PIC electron dynamics are essential: in the quasineutral
massless-electron hybrid model `B = 0` is an exact fixed point (E is the curl-free `∇pₑ`
term, so `−∇×E = 0`) and only the *bulk* ion moments couple to the field, so the beams'
`u_y` cancels and the ion-Weibel decays — verified. Here `B_z` grows exponentially, then
saturates as the beams isotropize.

    unstable ⇔ A = (u₀/vth)² > A_c = (c·k_min/ω_pe)²,   k_min = 2π/L_y,  ω_pe = √n₀

In an infinite domain any anisotropy is filamentation-unstable (Weibel 1959, Fried 1959
prove growth for arbitrary `A > 0` — there is no `A = 1` threshold); the periodic box
quantizes the transverse wavenumber, so growth requires the smallest admitted mode
`k_min = 2π/L_y` to lie inside the unstable band `k²c² < ω_pe²·A`. This run uses
`n₀ = 1` (`ω_pe = 1` in EMPIC units, `ε₀ = 1`), so the defaults `c = 3, L_y = 12π`
give `A_c = 0.25`.

Returns `(; wBz_max, anisotropy, unstable_theory, nsamples)` where `wBz_max` is the peak
`B_z` magnetic energy `½∫B_z² dV` and `anisotropy = (u₀/vth)²`.
"""
function weibel_growth(;
    u0::Real,
    vth::Real = 0.1,
    N::NTuple{2,Integer} = (8, 96),
    L::NTuple{2,Real} = (4π, 12π),
    nppc::Integer = 50,
    c::Real = 3.0,
    dt::Real = 0.05,
    nsteps::Integer = 600,
    seed::Integer = 1,
)
    T = Float64
    all(n -> n >= 4, N) || throw(ArgumentError("both N components must be ≥ 4"))
    nppc >= 1 || throw(ArgumentError("nppc must be positive"))
    nsteps >= 1 || throw(ArgumentError("nsteps must be ≥ 1"))
    u0T = _require_finite_nonnegative_real("u0", u0, T)      # 0 allowed (stable reference)
    vthT = _require_finite_positive_real("vth", vth, T)
    cT = _require_finite_positive_real("c", c, T)
    dtT = _require_finite_positive_real("dt", dt, T)
    LT = (
        _require_finite_positive_real("L[1]", L[1], T),
        _require_finite_positive_real("L[2]", L[2], T),
    )

    g = FourierGrid((Int(N[1]), Int(N[2])), LT)
    # spectral-leapfrog EM Courant on the 2-D grid: transverse wave ω=c·|k|, so stable
    # iff c·dt·|k|max ≤ 2 with the 2-D corner |k|max=√Σ(π/dxᵢ)² (a 1-D min(dx) estimate
    # under-counts on a near-isotropic grid and would admit an unstable dt). 1.9 = margin.
    Kmax = sqrt(sum((T(π) / d)^2 for d in g.dx))
    cT * dtT * Kmax <= T(1.9) || throw(
        ArgumentError(
            "c·dt·|k|max=$(round(cT * dtT * Kmax, sigdigits = 3)) exceeds the 2-D EM " *
            "leapfrog limit 1.9 at N=$N; reduce dt or c",
        ),
    )

    Np = Int(nppc) * prod(Int.(N))
    n0T = one(T)                                            # background density (ω_pe = √n₀)
    es = EMPIC(g, Np; n0 = n0T, c = cT)
    e = ParticleSet{2,T}(Np; q = -one(T), m = one(T))
    rng = MersenneTwister(Int(seed))
    load_uniform!(e, rng, (zero(T), zero(T)), LT)
    load_maxwellian!(e, rng, (zero(T), zero(T), zero(T)), (vthT, vthT, vthT))
    half = Np ÷ 2                                           # two counter-streaming halves (±u₀ x̂)
    @inbounds for p = 1:Np
        e.v[1][p] += p <= half ? u0T : -u0T
    end
    # de-mean the imposed drift so the net electron current is exactly zero regardless of
    # parity (0 for even Np; the −u₀ half has one extra particle when Np is odd)
    if !iseven(Np)
        shift = u0T / Np
        @inbounds for p = 1:Np
            e.v[1][p] += shift
        end
    end
    set_density_weight!(e, one(T), g)
    init_empic!(es, e)

    dV = prod(g.dx)
    Bz = es.B[3]
    wBz() = T(0.5) * sum(abs2, Bz) * dV
    wmax = wBz()
    ok = 0
    for s = 1:Int(nsteps)
        step_empic!(es, e, dtT)
        all(isfinite, Bz) || break
        wmax = max(wmax, wBz())
        ok += 1
    end
    A = (u0T / vthT)^2
    # box filamentation criterion: the mode grows iff k²c² < ω_pe²·A for the smallest
    # transverse wavenumber the periodic box admits, k_min = 2π/L_y (infinite-domain
    # theory is unstable for ANY A > 0; the box quantizes k). ω_pe = √n₀ (ε₀ = 1).
    A_c = (cT * (T(2π) / LT[2]) / sqrt(n0T))^2
    return (; wBz_max = wmax, anisotropy = A, unstable_theory = A > A_c, nsamples = ok)
end

# Load the particles and the field of the double Harris sheet of `reconnection_growth`. The
# parameters have been checked. Validation case 32 also uses it, with electron inertia.
function _harris_sheet!(
    ps::ParticleSet{2,T},
    B::NTuple{3,Matrix{T}},
    (LxT, LyT)::NTuple{2,T};
    sheet::Bool,
    λ::T,
    B0::T,
    Ti::T,
    Te::T,
    n_b::T,
    δ::T,
    seed::Integer,
) where {T}
    Nx, Ny = size(B[1])
    Np = length(ps.weight)
    rng = MersenneTwister(Int(seed))
    load_uniform!(ps, rng, (zero(T), zero(T)), (LxT, LyT))
    vth = sqrt(Ti)
    load_maxwellian!(ps, rng, (zero(T), zero(T), zero(T)), (vth, vth, vth))

    y1 = LyT / 4
    y2 = 3 * LyT / 4
    n0 = B0^2 / (2 * (Ti + Te))                       # Harris peak from pressure balance
    nprof(y) = sheet ? n_b + n0 * (sech((y - y1) / λ)^2 + sech((y - y2) / λ)^2) : one(T)
    V = LxT * LyT
    Yp = ps.x[2]
    invNp = V / Np
    @inbounds for p = 1:Np
        ps.weight[p] = nprof(Yp[p]) * invNp           # deposits the absolute density n(y)
    end

    Bx, By, Bz = B
    fill!(Bz, zero(T))
    xs = range(zero(T), LxT, length = Nx + 1)[1:Nx]
    ys = range(zero(T), LyT, length = Ny + 1)[1:Ny]
    kx = 2 * T(π) / LxT
    sh2(y, y0) = sech((y - y0) / λ)^2
    # The x mode is resolved exactly. Take the y derivative of the sampled
    # flux with the field solver's periodic operator so that DₓDᵧ = DᵧDₓ
    # even when the sheet is narrower than a cell.
    profile = [sh2(y, y1) - sh2(y, y2) for y in ys]
    slope = similar(profile)
    deriv!(slope, profile, FourierGrid((Ny,), (LyT,)), 1)
    @inbounds for j = 1:Ny, i = 1:Nx
        x = xs[i]
        y = ys[j]
        # divergence-free flux-function seed δψ=δ cos(kx x)[sech²₁−sech²₂]
        Bx[i, j] = sheet ? B0 * (tanh((y - y1) / λ) - tanh((y - y2) / λ) - one(T)) : B0
        Bx[i, j] += δ * cos(kx * x) * slope[j]         # δB_x = ∂_yδψ
        By[i, j] = δ * kx * sin(kx * x) * profile[j]   # δB_y = −∂_xδψ
    end
    return nothing
end

"""
    reconnection_growth(; sheet=true, λ=0.5, B0=1.0, Ti=0.25, Te=0.25, n_b=0.2, δ=0.05,
                          Nx=64, Ny=128, Lx=25.6, Ly=25.6, nppc=40, η=0.005,
                          dt=0.015, nsteps=400, NB=4, seed=1)

Drive the **tearing mode** of a Harris current sheet in the 2-D hybrid model with massless
electrons, whose field lines only the resistivity `η` can break. A periodic double-Harris
equilibrium is laid down,
`B_x(y) = B₀[tanh((y−y₁)/λ) − tanh((y−y₂)/λ) − 1]` with sheets at `y₁=L_y/4, y₂=3L_y/4`,
in pressure balance `n(y)(Tᵢ+Tₑ) + B_x²/2 = const` via the Harris density
`n(y) = n_b + n₀[sech²((y−y₁)/λ)+sech²((y−y₂)/λ)]`, `n₀ = B₀²/(2(Tᵢ+Tₑ))` (deposited
through per-particle weights); the electron fluid carries the sheet current `J = ∇×B`.
A **divergence-free** flux-function seed `δψ = δ cos(kₓx)[sech²₁−sech²₂]` (`kₓ=2π/Lₓ`)
perturbs both `δB_x=∂_yδψ` and `δB_y=−∂_xδψ`, launching the `m=1` tearing island.
The y derivative uses the periodic Fourier interpolant through the sampled flux.

The mode is tracked as the **coherent `m=1` power** of `B_y`
(`Σ_y |B̂_y(kₓ, y)|²` via `rfft` along x), which isolates it from the broadband particle
noise that dominates the total `B_y` energy. This power also contains the ideal deformation of
the sheet, so it does not measure the reconnected flux; validation case 32 does. In the tearing-
unstable sheet this mode grows ~exponentially; with `sheet=false` (uniform `B_x=B₀`,
no free energy) it stays flat — verified separation ~12×.

    tearing-unstable ⇔ sheet && kₓλ < 1   (long-wavelength tearing; Furth-Killeen-
                                            Rosenbluth 1963)

Returns `(; m1_max, m1_0, growth, tearing_theory, nsamples)` where `growth =
m1_max/m1_0` is the peak coherent-mode amplification.
"""
function reconnection_growth(;
    sheet::Bool = true,
    λ::Real = 0.5,
    B0::Real = 1.0,
    Ti::Real = 0.25,
    Te::Real = 0.25,
    n_b::Real = 0.2,
    δ::Real = 0.05,
    Nx::Integer = 64,
    Ny::Integer = 128,
    Lx::Real = 25.6,
    Ly::Real = 25.6,
    nppc::Integer = 40,
    η::Real = 0.005,
    dt::Real = 0.015,
    nsteps::Integer = 400,
    NB::Integer = 4,
    seed::Integer = 1,
)
    T = Float64
    Nx >= 8 || throw(ArgumentError("Nx must be ≥ 8"))
    Ny >= 8 || throw(ArgumentError("Ny must be ≥ 8"))
    nppc >= 1 || throw(ArgumentError("nppc must be positive"))
    nsteps >= 1 || throw(ArgumentError("nsteps must be ≥ 1"))
    NB >= 1 || throw(ArgumentError("NB must be ≥ 1"))
    λT = _require_finite_positive_real("λ", λ, T)
    B0T = _require_finite_positive_real("B0", B0, T)
    TiT = _require_finite_positive_real("Ti", Ti, T)
    TeT = _require_finite_nonnegative_real("Te", Te, T)
    nbT = _require_finite_nonnegative_real("n_b", n_b, T)
    δT = _require_finite_positive_real("δ", δ, T)   # δ=0 ⇒ no seed ⇒ m1_0=0 ⇒ growth=Inf
    LxT = _require_finite_positive_real("Lx", Lx, T)
    LyT = _require_finite_positive_real("Ly", Ly, T)
    ηT = _require_finite_nonnegative_real("η", η, T)
    dtT = _require_finite_positive_real("dt", dt, T)
    LyT > 4 * λT || throw(ArgumentError("Ly must exceed 4λ so the double-sheet lobes separate"))

    g = FourierGrid((Int(Nx), Int(Ny)), (LxT, LyT))
    # 2-D whistler CFL on the RK4 B-subcycle (d_i = 1): reject an unstable dt up front
    Kmax = sqrt(sum((T(π) / d)^2 for d in g.dx))
    ω_w = T(0.5) * (sqrt(Kmax^4 + 4Kmax^2) + Kmax^2)
    dt_cfl = T(0.9) * Int(NB) * T(2.8) / ω_w
    dtT <= dt_cfl || throw(
        ArgumentError(
            "dt=$dt exceeds the 2-D whistler-CFL limit $(round(dt_cfl, sigdigits = 3)) " *
            "at (Nx,Ny)=($Nx,$Ny); reduce dt or raise NB",
        ),
    )

    Np = Int(nppc) * Int(Nx) * Int(Ny)
    st = HybridStepper(g, HybridModel(IsothermalElectrons(TeT); η = ηT), CIC(), Np)
    ps = ParticleSet{2,T}(Np)
    _harris_sheet!(
        ps,
        st.fields.B,
        (LxT, LyT);
        sheet,
        λ = λT,
        B0 = B0T,
        Ti = TiT,
        Te = TeT,
        n_b = nbT,
        δ = δT,
        seed,
    )
    init!(st, ps)
    By = st.fields.B[2]

    # coherent m=1 tearing amplitude: Σ_y |rfft_x(B_y)[2, y]|² (preallocated plan)
    plan = plan_rfft(By, 1)
    Ghat = plan * By
    function m1amp()
        mul!(Ghat, plan, By)
        s = zero(T)
        @inbounds for j in axes(Ghat, 2)
            s += abs2(Ghat[2, j])
        end
        return s
    end
    m0 = m1amp()
    mmax = m0
    ok = 0
    for s = 1:Int(nsteps)
        step!(st, ps, dtT; NB = Int(NB))
        all(isfinite, By) || break
        mmax = max(mmax, m1amp())
        ok += 1
    end
    return (;
        m1_max = mmax,
        m1_0 = m0,
        growth = mmax / m0,
        tearing_theory = sheet && (2 * T(π) / LxT * λT < one(T)),
        nsamples = ok,
    )
end
