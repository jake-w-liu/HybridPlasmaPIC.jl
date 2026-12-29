using HybridPlasmaPIC, LinearAlgebra, Random, Serialization, Test, Main.TestSupport
const H = HybridPlasmaPIC
const snapshot = toroidal_hybrid_snapshot
const report = toroidal_hybrid_diagnostics
Base.Experimental.@compiler_options optimize = 0

function edges(g::ToroidalGrid{T}) where {T}
    n, m, l = gridsize(g)
    return (zeros(T, n, m, l), zeros(T, n + 1, m, l), zeros(T, n + 1, m, l))
end

# Construct the matrices independently using geometric distances rather
# than the implementation's reduced coefficients and compact stencil.
function radial_weights(n, theta)
    r = collect(1:n+1) .- 0.5
    z = theta ? r .^ 2 : r
    wall = theta ? n^2 : n
    D = zeros(n, n)
    P = zeros(n, n - 1)
    for i = 2:n
        left, right = z[i] - z[i-1], z[i+1] - z[i]
        D[i, i-1] = 2right / (left + right)
        D[i, i] = -2
        if i < n
            D[i, i+1] = 2left / (left + right)
        else
            ghost = (z[i+1] - wall) / (wall - z[i])
            D[i, i] -= ghost * 2left / (left + right)
        end
        if !theta && i == 2
            P[i, 1] = r[i]
        else
            b = theta ? min(i, n - 1) : i - 1
            w = (r[i]^2 - (b - 1)^2) / (b^2 - (b - 1)^2)
            P[i, b-1] = (1 - w) * r[i] / (b - 1)
            P[i, b] = w * r[i] / b
        end
    end
    W = Diagonal(1 .- (1 .- (r[1:n] ./ r[n]) .^ 2) .^ 3)
    share = theta ? 0.5 : ((n - 1)^2 - (n - 1.5)^2) / (2 * (n - 1))
    return share * P' * W * D / (D[n, n] + D[n-1, n])
end

@testset "Tangential line integrals up to the PEC in $T" for T in (Float32, Float64)
    # A Cartesian y,z field on the zero-angle rays samples both tangents.
    for n in (3, 4, 8)
        g = ToroidalGrid(3.5, 1.25, n, 7, 9; T)
        kt, kp = radial_weights(n, true), radial_weights(n, false)
        for cell = 1:n
            u = Float64.(collect(1:n) .== cell)
            field = [(zero(T), T(u[i]), T(u[i])) for i = 1:n, j = 1:7, k = 1:9]
            _, et, ep = H._tg_integrals(g, field)
            for b = 1:n-1
                r = b * g.dr
                R = g.R0 + r * cos(g.dθ / 2)
                avg = (u[b] + u[b+1]) / 2
                mean = avg + kt[b, cell]
                area = avg + (u[b+1] - u[b]) / (8b) + kp[b, cell]
                @test et[b+1, 1, 1] / (2r * sin(g.dθ / 2)) ≈ mean atol = 16eps(T)
                @test ep[b+1, 1, 1] / (2R * sin(g.dφ / 2)) ≈ area atol = 16eps(T)
            end
            @test all(iszero, et[end, :, :]) && all(iszero, ep[end, :, :])
        end
    end
end

@testset "Oriented fluxes of a uniform vertical field in $T" for T in (Float32, Float64)
    # Aφ = R/2 gives B = ẑ. Integrate the z-projection of each oriented
    # surface directly. The chart order (r,θ,φ) is left-handed.
    g = ToroidalGrid(3.5, 1.25, 4, 7, 5; T)
    n, m, l = gridsize(g)
    a = n * g.dr
    measures = toroidal_metrics(g)
    @test sum(measures.volume) * l ≈ 2pi^2 * g.R0 * a^2 rtol = 16eps(T)
    @test sum(measures.area[1][end, :]) * l ≈ 4pi^2 * g.R0 * a rtol = 16eps(T)
    @test sum(measures.area[3]) ≈ pi * a^2 rtol = 16eps(T)
    @test all(iszero, measures.area[1][1, :])
    e = edges(g)
    for j = 1:m, i = 1:n+1
        r = (i - 1) * g.dr
        R = g.R0 + r * cos(g.θ[j] - g.dθ / 2)
        e[3][i, j, :] .= R^2 * g.dφ / 2
    end
    br, bt, bp = toroidal_curl(g, e)
    @test all(iszero, bp)
    # The subtractions lose digits proportional to the largest potential.
    budget = 16eps(T) * maximum(e[3])
    for j = 1:m
        θ = g.θ[j]
        @test all(iszero, br[1, j, :])
        for i = 1:n
            r = i * g.dr
            radial = r * g.dφ * (2g.R0 * sin(θ) * sin(g.dθ / 2) + r * sin(2θ) * sin(g.dθ) / 2)
            @test maximum(abs, br[i+1, j, :] .- radial) <= budget
            poloidal = measures.area[2][i, j] * cos(θ - g.dθ / 2)
            @test maximum(abs, bt[i, j, :] .- poloidal) <= budget
        end
    end
    e[3][1, 2, 1] += 1
    @test_throws "collapsed" toroidal_curl(g, e)
    g.r[1] = 0
    @test_throws "unresolved" toroidal_metrics(g)
end

# Independent composite Gauss quadrature of r (R₀ + r cos θ) dr dθ dφ.
# Split at the centres and faces. Three radial points integrate a quartic.
# Eight angular points resolve the smooth trigonometric factor on each
# half interval. One sample at each φ centre integrates the periodic hat.
function uniform_population(g::ToroidalGrid{T}) where {T}
    n, m, l = gridsize(g)
    rrule = ((-sqrt(3 / 5), 5 / 9), (0.0, 8 / 9), (sqrt(3 / 5), 5 / 9))
    trule = (
        (0.1834346424956498, 0.3626837833783620),
        (0.5255324099163290, 0.3137066458778873),
        (0.7966664774136267, 0.2223810344533745),
        (0.9602898564975363, 0.1012285362903763),
    )
    p = ParticleSet{3,T}(4n * m * l * 3 * 8)
    dr, dt, dp = Float64(g.dr), 2π / m, 2π / l
    index = 0
    for k = 0:l-1, j = 0:2m-1, i = 0:2n-1
        for (u, wr) in rrule, (v, wt) in trule, sign in (-1, 1)
            index += 1
            r, t = (2i + 1 + u) * dr / 4, (2j + 1 + sign * v) * dt / 4
            R = g.R0 + r * cos(t)
            p.x[1][index] = R * cos(k * dp)
            p.x[2][index] = R * sin(k * dp)
            p.x[3][index] = r * sin(t)
            p.v[3][index] = 1
            p.weight[index] = wr * wt * dr * dt * dp * r * R / 16
        end
    end
    return p
end

@testset "A uniform physical population stays uniform up to the axis and wall" begin
    for T in (Float32, Float64), (R0, m, l) in ((2.75, 5, 4), (1.01, 4, 3))
        g = ToroidalGrid(R0, 1, 3, m, l; T)
        p = uniform_population(g)
        st = ToroidalHybridPIC(g, p)
        s = snapshot(st)
        # Each cell receives hundreds of rounded products in grid precision.
        @test maximum(abs, s.density .- 1) < 512eps(T)
        @test maximum(j -> abs(j[3] - 1), s.ion_current) < 512eps(T)
        # Integrating an arbitrary gathered field against the population
        # must reproduce its physical-volume integral, including the fan.
        rng = Xoshiro(247)
        field = [Tuple(randn(rng, T, 3)) for i = 1:3, j = 1:m, k = 1:l]
        weights = H._tg_weights(g)
        power = sum(eachindex(p.weight)) do i
            shape = H._tg_shape(g, st.state.x[i], weights)
            Float64(p.weight[i]) * H._tg_gather(g, field, shape, weights)[3]
        end
        volume = toroidal_metrics(g).volume
        expected = sum(volume[I[1], I[2]] * field[I][3] for I in CartesianIndices(field))
        @test abs(power - expected) <= 128eps(T) * sum(volume) * l
    end
end

@testset "The first Cartesian moment has no leading radial shift" begin
    # In the cylindrical limit the gathered transverse position on a ray
    # is r, even on the innermost intervals. Curvature adds O(dr²/R₀).
    for m in (7, 8)
        g = ToroidalGrid(2^20, 1, 4, m, 3)
        field = [(r * cos(t), r * sin(t), 1.0) for r in g.r, t in g.θ, _ in g.φ]
        weights = H._tg_weights(g)
        for b = 1:3
            r = b * g.dr
            shape = H._tg_shape(g, (g.R0 + r, 0.0, 0.0), weights)
            x, z, unit = H._tg_gather(g, field, shape, weights)
            @test abs(x - r) < g.dr^2 / g.R0
            @test abs(z) <= 8eps()
            @test abs(unit - 1) <= 8eps()
        end
    end
end

function fresh(; dt_scale = 1.0)
    g = ToroidalGrid(3.5, 1.25, 4, 7, 9)
    p = ParticleSet{3,Float64}(3; q = 1.7, m = 0.7)
    for i = 1:3
        pos = to_cartesian(g, 0.15i + 0.1, 0.71i, 0.58i)
        for d = 1:3
            p.x[d][i] = pos[d]
            p.v[d][i] = 0.05sin(i + d) * dt_scale
        end
    end
    p.weight .= (0.75, 0.27, 1.3)
    p.tag .= (3, 4, 5)
    e = edges(g)
    for i in eachindex(g.r), j in eachindex(g.θ), k in eachindex(g.φ)
        e[1][i, j, k] = 0.003cos(g.θ[j]) + 0.007sin(g.φ[k]) * g.r[i]
        i == 1 && continue
        e[2][i, j, k] = 0.007sin(g.φ[k])
        e[3][i, j, k] = 0.009sin(g.θ[j]) * cos(g.φ[k])
    end
    return ToroidalHybridPIC(
        g,
        p;
        toroidal_field = 0.9,
        potential = e,
        permeability = 1.4,
        background_charge_density = 1.75,
    )
end

@testset "Virtual work of Ampère, ion gather and the moving Hall plasma" begin
    st = fresh()
    g, s, d = st.mesh, snapshot(st), report(st)
    t = toroidal_metrics(g)
    rng = Xoshiro(27)
    virtual = [Tuple(randn(rng, 3)) for i in g.r, j in g.θ, k in g.φ]
    # The adjoint must hold for a field independent of the Ohm law.
    for field in (virtual, s.electric)
        line = H._tg_integrals(g, field)
        @test all(iszero, line[2][end, :, :])
        @test all(iszero, line[3][end, :, :])
        curl = toroidal_curl(g, line)
        magnetic = sum(sum(f .* h .* c) for (f, h, c) in zip(s.flux, t.hodge, curl)) / 1.4
        work(j) = sum(t.volume[I[1], I[2]] * dot(j[I], field[I]) for I in CartesianIndices(field))
        @test magnetic ≈ work(s.current) atol = 128eps()
        p = s.ions
        gathered = map(eachindex(p.weight)) do i
            shape = H._tg_shape(g, ntuple(c -> p.x[c][i], 3))
            p.q * p.weight[i] * dot(H._tg_gather(g, field, shape), ntuple(c -> p.v[c][i], 3))
        end
        @test sum(gathered) ≈ work(s.ion_current) atol = 128eps()
        field === s.electric && @test magnetic ≈ sum(gathered) atol = 128eps()
    end
    @test d.total_ion_charge ≈ s.ions.q * sum(s.ions.weight) rtol = 32eps()
    @test abs(d.ion_power) > 1e-4
    # The continuous-time Ohm and Lorentz signs are independently checked.
    for I in CartesianIndices(s.electric)
        expected =
            cross(collect(s.current[I] .- s.ion_current[I]), collect(s.magnetic[I])) /
            (s.density[I] + 1.75)
        @test collect(s.electric[I]) ≈ expected atol = 32eps()
    end
    h = 2.0^-19
    step!(st, h)
    after, z = report(st), snapshot(st)
    @test (after.ion_kinetic_energy - d.ion_kinetic_energy) / h ≈ d.ion_power rtol = 2e-4
    @test (after.magnetic_energy - d.magnetic_energy) / h ≈ -d.ion_power rtol = 2e-4
    for i = 1:3
        v = [s.ions.v[c][i] for c = 1:3]
        shape = H._tg_shape(g, ntuple(c -> s.ions.x[c][i], 3))
        e = collect(H._tg_gather(g, s.electric, shape))
        b = collect(H._tg_gather(g, s.magnetic, shape))
        dv = ([z.ions.v[c][i] for c = 1:3] - v) / h
        @test dv ≈ (1.7 / 0.7) * (e + cross(v, b)) rtol = 5e-5
    end
end

function evolved(n)
    st = fresh()
    initial = report(st)
    for k = 1:n
        step!(st, 1 / (16n))
    end
    s, d = snapshot(st), report(st)
    @test d.max_divergence <= 64eps()
    @test d.toroidal_flux ≈ initial.toroidal_flux rtol = 32eps()
    return vcat(s.ions.x..., s.ions.v...), vcat(vec.(s.flux)...)
end

@testset "Wall exclusion, clock provenance and weighted range in $T" for T in (Float32, Float64)
    g = ToroidalGrid(4, 1, 4, 8, 8; T)
    p = ParticleSet{3,T}(1)
    make(; kw...) = ToroidalHybridPIC(g, p; background_charge_density = 1, kw...)
    # In both cases two rounded hypot calls put an exterior point inside.
    point =
        T === Float32 ? (4.993902f0, 0.24533468f0, 0.012271538f0) :
        (4.409589719823206, 2.3569748102196346, 0.006135884649154475)
    x, y, z = BigFloat.(point)
    @test hypot(hypot(x, y) - 4, z) > 1
    p.x[1][1], p.x[2][1], p.x[3][1] = point
    @test_throws "outer wall" make()

    # Tangential free flight. All stages and the endpoint lie strictly
    # inside, but exactly half a unit of travel exhausts the opening ball.
    p.x[1][1], p.x[2][1], p.x[3][1] = 4, 0, 0.5
    p.v[2][1] = 1
    st = make()
    check_rejected(() -> step!(st, T(0.5)), "cannot exclude", st)
    step!(st, prevfloat(T(0.5)))
    @test snapshot(st).ions.x[2][1] == prevfloat(T(0.5))
    st.time = st.last_dt = T(0.25)
    @test_throws "clock" report(st)
    @test_throws "clock" step!(st, T(0.01))
    in_directory() do dir
        @test_throws "clock" save_checkpoint(joinpath(dir, "raw"), st)
        @test_throws "clock" archive_run(joinpath(dir, "archive"), st)
        @test isempty(readdir(dir))
    end
    @test st.step == 1
    st.time = st.last_dt = prevfloat(T(0.5))
    step!(st, T(0.01))
    st.step = 3
    @test_throws "clock" snapshot(st)
    st.step = 2
    @test report(st).step == 2

    # A charge split eight ways on the axis can disappear before division
    # by the much smaller cell volume. The current is also representable.
    p.x[3][1] = 0
    p.q = nextfloat(zero(T))
    st = make()
    s = snapshot(st)
    @test report(st).total_ion_charge == p.q
    volume = toroidal_metrics(g).volume
    for j in eachindex(g.θ)
        ρ = T(BigFloat(p.q) / (8 * BigFloat(volume[1, j])))
        @test s.density[1, j, 1] == ρ > 0
        @test s.ion_current[1, j, 1] == (0, ρ, 0)
    end
    p.x[1][1] = 16
    @test_throws "vanished" ToroidalHybridPIC(
        ToroidalGrid(16, 4, 4, 8, 8; T),
        p;
        background_charge_density = 1,
    )
    p.x[1][1] = 4

    # Individual currents overflow. Their sum in each cell is exactly zero.
    q = ldexp(one(T), T === Float32 ? 120 : 1010)
    pair = ParticleSet{3,T}(2; q)
    pair.x[1] .= 4
    pair.x[2] .= pair.x[3] .= 0
    pair.v[3] .= (2^20, -2^20)
    st = ToroidalHybridPIC(g, pair; background_charge_density = 1)
    @test all(v -> all(iszero, v), snapshot(st).ion_current)
    @test report(st).total_ion_charge ≈ 2q rtol = 8eps(T)

    # The squares underflow, while the weighted energies are normal.
    speed = ldexp(one(T), T === Float32 ? -80 : -550)
    p.q = 1
    p.m = ldexp(one(T), T === Float32 ? 100 : 1000)
    p.v[2][1] = speed
    @test report(make()).ion_kinetic_energy == T(BigFloat(p.m) * BigFloat(speed)^2 / 2)
    p.m = inv(p.m)
    p.v[2][1] = inv(speed)
    @test report(make()).ion_kinetic_energy == T(BigFloat(p.m) / BigFloat(speed)^2 / 2)
    p.m = 1
    p.v[2][1] = 0
    mu = ldexp(one(T), T === Float32 ? -120 : -990)
    st = make(; permeability = mu, toroidal_field = speed)
    flux = snapshot(st).flux[3]
    hodge = toroidal_metrics(g).hodge[3]
    expected = sum(BigFloat(f)^2 * hodge[I[1], I[2]] for (I, f) in pairs(flux)) / (2 * BigFloat(mu))
    @test report(st).magnetic_energy == T(expected) > 0
end

@testset "Both ions and fluxes converge at RK4 order on a smooth segment" begin
    coarse, medium, fine = evolved.((2, 4, 8))
    for i = 1:2
        @test 12 < norm(coarse[i] - medium[i]) / norm(medium[i] - fine[i]) < 20
    end
end

@testset "A rounded cylindrical radius cannot move an ion onto the axis in $T" for T in (
    Float32,
    Float64,
)
    R0 = ldexp(one(T), precision(T))
    g = ToroidalGrid(R0, 1, 5, 5, 3; T)
    p = ParticleSet{3,T}(1)
    p.x[1][1], p.x[2][1], p.x[3][1] = R0, sqrt(R0), 0
    # This point is at the third centre to mesh precision. Rounding the
    # cylindrical radius first would distribute it over the first ring.
    x, y = BigFloat(R0), BigFloat(p.x[2][1])
    @test T(hypot(x, y) - x) == g.r[3]
    @test hypot(p.x[1][1], p.x[2][1]) == R0
    model = ToroidalHybridPIC(g, p; background_charge_density = 1)
    charge = snapshot(model).density .* toroidal_metrics(g).volume
    @test sum(charge[3, :, :]) ≈ 1 rtol = 8eps(T)
    @test all(iszero, charge[1, :, :])
    @test iszero(H._tg_major_offset(T(5), T(3), T(4)))
end

@testset "An ion passes through the axis, and the vacuum field is stationary" begin
    g = ToroidalGrid(4, 1, 3, 5, 7; T = Float32)
    p = ParticleSet{3,Float32}(1)
    p.x[1][1], p.x[2][1], p.x[3][1] = 4, 0, -1 / 16
    p.v[3][1] = 1
    model = ToroidalHybridPIC(g, p; background_charge_density = 1)
    step!(model, 1 / 16)
    s = snapshot(model)
    @test s.ions.x[3] == [0]
    charge = s.density .* toroidal_metrics(g).volume
    @test charge[1, :, 1] ≈ fill(1 / 5, 5) rtol = 8eps(Float32)
    @test sum(charge) ≈ 1 rtol = 8eps(Float32)
    step!(model, 1 / 16)
    @test snapshot(model).ions.x[3] == [1 / 16]
    @test p.x[3] == [-1 / 16]
    s.ions.v[1][1] = NaN
    @test iszero(snapshot(model).ions.v[1][1])
    vacuum = ToroidalHybridPIC(
        g,
        ParticleSet{3,Float32}(0);
        toroidal_field = 1,
        background_charge_density = 1,
    )
    b = snapshot(vacuum).magnetic
    step!(vacuum, 1 / 512)
    @test maximum(v -> maximum(abs, v), snapshot(vacuum).current) < 64eps(Float32)
    @test maximum(v -> maximum(abs, v), map((x, y) -> x .- y, b, snapshot(vacuum).magnetic)) <
          8eps(Float32)
end

@testset "Rejection, recovery and latest-step replay" begin
    st = fresh()
    @test step!(st, 0) === st
    check_rejected(() -> step!(st, -1), "nonnegative", st)
    check_rejected(() -> step!(st, 1e-312), "subnormal", st)
    check_rejected(() -> step!(st, prevfloat(BigFloat(2floatmin()))), "before conversion", st)
    st._busy[] = true
    @test_throws "active operation" step!(st, 1 / 64)
    st._busy[] = false
    g = st.mesh
    p = ParticleSet{3,Float64}(1)
    p.x[1][1], p.x[2][1], p.x[3][1] = 4.6, 0, 0
    p.v[2][1] = 1
    # All four RK nodes lie inside, but the conservative flight bound fails.
    wall = ToroidalHybridPIC(g, p; background_charge_density = 1)
    check_rejected(() -> step!(wall, 0.2), "cannot exclude", wall)
    check_rejected(() -> step!(wall, 3), "outer wall", wall)
    step!(wall, 0.1)
    @test snapshot(wall).ions.x[2][1] ≈ 0.1
    bad = edges(g)
    bad[2][end, 1, 1] = 1
    check_inputs(
        "positive density" => () -> ToroidalHybridPIC(g, p),
        "nonnegative" => () -> ToroidalHybridPIC(g, p; background_charge_density = -1),
        "tangential" => () -> ToroidalHybridPIC(g, p; potential = bad),
        "permeability" => () -> ToroidalHybridPIC(g, p; permeability = 0),
        "grid-precision" => () -> ToroidalHybridPIC(g, ParticleSet{3,Float32}(1)),
    )
    change(s) = (s.state.x[1] = (3.6, 0.0, 0.0); s)
    check_restart(
        fresh,
        s -> step!(s, s.step == 0 ? 1 / 128 : 1 / 64);
        refused = [
            "replayed step" => change,
            "schema" => s -> merge(s, (schema = 5,)),
            "schema" => s -> merge(s, (schema = 3,)),
            "schema" => s -> merge(s, (schema = 3.0,)),
            "schema" => s -> merge(s, (schema = 2,)),
            "schema" => s -> merge(s, (schema = 1,)),
            "phase" => s -> merge(s, (phase = :cartesian_ions_edge_potential_rk4,)),
            "inventory" => s -> merge(s, (configuration = merge(s.configuration, (m = 1.0,)),)),
            "clock" => s -> merge(s, (time = nextfloat(s.time),)),
            "aliases" => s -> merge(s, (opening = s.state,)),
        ],
    )
end

@testset "A schema $schema opening survives until the first new step" for schema in (1, 2, 3)
    in_directory() do dir
        raw, archive = joinpath(dir, "old"), joinpath(dir, "archive")
        st = step!(fresh(), 1 / 128)
        save_checkpoint(raw, st)
        current = deserialize(raw)
        @test current.schema === 4
        legacy = H._tg_rk4(
            st.mesh,
            toroidal_metrics(st.mesh),
            st.configuration,
            st.opening,
            st.last_dt,
            schema,
        )
        @test !isequal(legacy, current.state)
        phase =
            schema == 1 ? :cartesian_ions_edge_potential_rk4 :
            schema == 2 ? :cartesian_ions_edge_potential_pec_rk4 :
            :cartesian_ions_edge_potential_volume_rk4
        old = merge(current, (; schema, phase, state = legacy))
        serialize(raw, merge(old, (state = current.state,)))
        check_rejected(() -> load_checkpoint!(st, raw), "replayed step", st)
        serialize(raw, old)
        load_checkpoint!(st, raw)
        @test isequal(st.state, legacy)
        step!(st, 0)
        check_rejected(() -> step!(st, -1), "nonnegative", st)
        archive_run(archive, st)
        @test isequal(load_run(archive).state, old)
        restored = fresh()
        load_archive!(restored, archive)
        @test isequal(report(st), report(restored))
        expected = H._tg_rk4(st.mesh, toroidal_metrics(st.mesh), st.configuration, legacy, 1 / 64)
        for model in (st, restored)
            step!(model, 1 / 64)
            @test isequal(model.state, expected)
            save_checkpoint(raw, model)
            @test deserialize(raw).schema === 4
        end
    end
end

@testset "A contained ion with finite energy and large velocity in $T" for T in (Float32, Float64)
    grid = ToroidalGrid(16, 8, 4, 4, 4; T)
    m = floatmin(T)
    h = 2m
    for direction in (-1, 1)
        v = T(direction) / m
        ions = ParticleSet{3,T}(1; m)
        ions.x[1][1] = 16
        ions.v[3][1] = v
        make() = ToroidalHybridPIC(grid, ions; background_charge_density = 1)
        st = make()
        @test report(st).ion_kinetic_energy == abs(v) / 2
        # Force-free stage heights are 0, 1, 1, 2 (up to sign).
        # Six times the speed overflows before the final RK division.
        step!(st, h)
        @test snapshot(st).ions.x[3] == T[2direction]
        @test report(st).ion_kinetic_energy == abs(v) / 2
        @test report(st).time == h
        in_directory() do dir
            raw, archive = joinpath(dir, "raw"), joinpath(dir, "archive")
            save_checkpoint(raw, st)
            archive_run(archive, st)
            for other in (load_checkpoint!(make(), raw), load_archive!(make(), archive))
                @test isequal(other.state, st.state)
                check_rejected(() -> step!(other, 3h), "outer wall", other)
                step!(other, 2h)
                @test snapshot(other).ions.x[3] == T[6direction]
                @test report(other).time == 3h
            end
        end
    end
end
