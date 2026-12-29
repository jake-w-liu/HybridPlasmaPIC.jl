# Independent relativistic waterbag reference

The particles have charge q = −2, mass m = 4 and mean number density n = 1/2, balanced by charge +1. Permittivity is one, so q/m = −1/2 and the squared plasma frequency is n q²/m = 1/2. The light speed is 2. Let e have value 1/√D on active axes and zero otherwise. The wave number is κ = π√D/4 with phase κs along s = e·x. The proper velocity is u e + b, with fixed |b| = 1 perpendicular to e. Put α = 1 + |b|²/c² and γ(u)² = α + u²/c². The physical velocity along the wave is v(u) = u/γ(u) and the kinetic energy per particle is m c² (γ−1). We load uniformly in u between −a and a with a = 1.5, then shift u by A cos(κs) at A = 1/16. There is no random spatial or velocity sampling in the main study.

## Nonlinear continuum

The one-dimensional relativistic waterbag construction is given in [Burton and Noble, section 2, equations 34–35 and 39–40](https://arxiv.org/pdf/0908.4498#page=5). Here the nonzero transverse proper velocity is constant because the self-field is longitudinal. The phase-space flow in (s,u) has zero divergence. The density remains n/(2a) inside two moving edges u₋ and u₊. Their equations and the mean-zero Poisson field are

    ∂ₜ u± + ∂ₛ [c² γ(u±)] = (q/m) E,
    ∂ₛ E = 1 − (u₊−u₋)/(2a),    mean E = 0.

The derivative of the flux is u/γ, so the edges are particle characteristics. A uniform drift of charge has no effect on the projected electrostatic mean. The code evolves the two edges by Fourier collocation and RK4 and solves directly for E by a zero-mean antiderivative. It compares 17 modes and 256 time steps with 33 modes and 512 time steps. The energy diagnostic integrates c²(γ−1) over u analytically.

To check graph validity, let W bound |u± ∓ a| and P = 8/√D be the period along s. Then |∂ₛ E| ≤ W/a. A mean-zero periodic function is bounded by P/4 times its Lipschitz constant, by averaging the shortest distance around the period. Along either family of characteristics, W(t) ≤ A exp(Pt/(8a)) ≤ A exp(2/3) for t ≤ 1. The two edges remain separated. The largest absolute slope of either edge satisfies R′ ≤ R² + B with B = A exp(2/3)/(2a), since 0 < v′(u) ≤ 1. The comparison solution √B tan(√B t + atan(κ A/√B)) stays below 0.15 through t=1 even in D3. Thus no overturned edge invalidates this reference on the sampled interval.

## Linear check

Linearizing around ±a with g = γ(a) gives counter-propagating edge speeds ±a/g. The symmetric initial shift excites E(0)=0 and E′(0)=A cos(κs)/g. The mode frequency obeys Ω²=(κa/g)²+n q²/(mg). The cosine coefficient divided by A is sin(Ωt)/(g Ω). The finite-amplitude reference approaches this limit independently at amplitudes 1/256 and 1/512 after cancellation of the leading even correction to the normalized coefficient.

## Particle and time controls

A translation through an integral number of cells leaving the sum of grid indices unchanged modulo the side count M preserves all particles of a given velocity stream. For one representative per class, convolve the four real cardinal cubic weights from each active axis, retaining each periodic image. The measured displacements include transverse motion divided by the instantaneous γ. Each positive diagonal harmonic l gives a real sine kernel 2 sin(2πl(i−j)/M)/(M l κ) for the longitudinal field. The derivative extinguishes a joint Nyquist frequency. Gathering with the transposed same weights and kicking u by (q/m) E leaves zero net force in exact arithmetic. The plane model generates the discrete finite-time state by split half-kicks and a drift. It compares 512 and 1024 intervals at fixed M=8 and extrapolates in Δt² for the temporal reference. It also compares 32 and 256 steps at fixed mesh. The warm mesh gate uses M=8,16,32 at 32 steps against the nonlinear continuum. The CPU-only M=64 control uses 256 steps. Both controls use the same physical duration.

The observed mode is twice the grid average of e·E exp(−iκs) with full projected direction and phase. Relative field discrepancy is the complex difference divided by A. The Gauss residual is |iκ E₁−ρ₁|/A. Shape, mode, normalization and limits are identical in observe_original.jl and observe.jl. The latter retains the addition errors of the complex Fourier sums, measured separately on constructed exact planes in largelayout.jl. These host metric tests exercise no resident kernels.

## Additional sampling control

For a separate D1 stochastic test use M = 8 and 32 steps, loading K = 4, 16 or 64 independent uniformly distributed proper speeds at each cell center. Use Xoshiro seed blocks 260001–260064 and 261001–261064, with the same seeds paired across counts. Only the velocity sampling varies. At t = 0 the field vanishes, but its first derivative fluctuates. Write θ = 2π/M. The four cubic weight derivatives at the cell center are −1/8, −5/8, 5/8 and 1/8. The derivative of the sampled field coefficient is thus 2ν/M times the sum over cells of mean v times exp[−iθ(j+1/2)] with ν = (sin(3θ/2)+5 sin(θ/2))/(4θ). Independent draws give exact initial variance 4ν² Σⱼ Varⱼ(v)/(K M²). The first and second velocity moments follow by integrating u/γ and u²/γ² on the shifted interval. For t=1 report the standard deviation about the complex sample mean, its logarithmic slope across the three sizes and paired jackknife uncertainty. The evolved variance is not presumed to equal the initial one.