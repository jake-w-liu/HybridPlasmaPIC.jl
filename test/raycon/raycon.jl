# Rays of radio waves in a tokamak, their conversion into other waves and their absorption.
# Reference numbers come from the original MATLAB program RAYCON (tools/raycon_reference.m).
using HybridPlasmaPIC, LinearAlgebra, Test, Main.TestSupport
using HybridPlasmaPIC.Raycon
const R = HybridPlasmaPIC.Raycon

const REFERENCE =
    Dict(map(eachline(joinpath(@__DIR__, "../reference/raycon_reference.txt"))) do line
        name, numbers = split(line, '\t')
        return String(name) => parse.(Float64, split(numbers))
    end)
reference(name) = REFERENCE[name]
value(name) = only(reference(name))
points(name) = 1:Int(value("$name/npts"))
# Every number must agree within a part of its reference or within an absolute limit.
agree(found, expected; options...) =
    @test all(map((a, b) -> isapprox(a, b; options...), Tuple(found), Tuple(expected)))

# The plasma of Alcator C-Mod with electrons, deuterium and helium-3.
const CMOD = cmod_parameters()
const FULL = cmod_parameters(; model = :cld3x3)
const LAUNCH = (s = 0.4, theta = 0.001, kr = -31.5, kz = 0.0)
const START = launch_ray(CMOD; LAUNCH...)
# The fields with one entry for each species, and the arguments of the constructor.
const SPECIES = (:amass, :acharge, :n0, :na, :nb, :t0, :ta, :tb)
const ARGUMENTS = (:cnst, :eq, SPECIES..., :freq, :kphi, :model)
changed(; changes...) =
    RayconProblem(; (name => getfield(CMOD, name) for name in ARGUMENTS)..., changes...)
# Polar coordinates around the magnetic axis. The angle turns downwards.
polar(eq, r, z) = (hypot(r - eq.r0, z), atan(-z, r - eq.r0))
slope(f, x, h) = (f(x + h) - f(x - h)) / 2h
# The derivatives of a function of r and z.
slopes(f, (r, z), h) = slope(x -> f(x, z), r, h), slope(x -> f(r, x), z, h)

@testset "The flux normalization survives reconstruction for feedback" begin
    values = (b0 = 7.9f0, r0 = 0.67f0, q0 = 2.0f0, iaspr = 0.22f0 / 0.67f0, elong = 1.6f0)
    eq = SolovevEquilibrium(; values...)
    @test eq === SolovevEquilibrium(; map(Float64, values)...)
    record = HybridPlasmaPIC._tah_rf_ray_record(changed(; eq))
    @test HybridPlasmaPIC._tah_rf_ray_problem(record).eq === eq
    for radius in (1e-200, 1e200)
        @test_throws "flux normalization" SolovevEquilibrium(; values..., r0 = radius)
    end
end

@testset "The flux surfaces of the equilibrium" begin
    eq = CMOD.eq
    full = solovev_flux(eq, 0.18, -0.1; order = 3)
    for (order, count) in ((false, 1), (0x01, 3), (big(2), 6))
        lower = solovev_flux(eq, 0.18, -0.1; order)
        @test keys(lower) == keys(full)[1:count]
        @test values(lower) == values(full)[1:count]
    end
    for k in points("solovev")
        flux = solovev_flux(eq, value("solovev/$k/rho"), value("solovev/$k/theta"); order = 3)
        found = values(flux)
        expected = [value("solovev/$k/$name") for name in keys(flux)]
        agree(found, expected; rtol = 1e-9, atol = 1e-9)
    end
    # Each derivative is the slope of the derivative before it.
    chain = (
        (:sflx, :dsdr, :dsdz),
        (:dsdr, :dsdr2, :dsdrz),
        (:dsdz, :dsdrz, :dsdz2),
        (:dsdr2, :dsdr3, :dsdr2z),
        (:dsdz2, :dsdrz2, :dsdz3),
    )
    flux(r, z) = solovev_flux(eq, polar(eq, r, z)...; order = 3)
    for place in ((0.71, -0.02), (0.73, 0.15)), (name, names...) in chain
        found = slopes((r, z) -> getproperty(flux(r, z), name), place, 1e-6)
        expected = [getproperty(flux(place...), key) for key in names]
        agree(found, expected; rtol = name === :sflx ? 1e-7 : 1e-6, atol = 1e-6)
    end
    flat = SolovevEquilibrium(; b0 = 1.0, r0 = 1.0, q0 = 1.0, iaspr = 0.3, elong = 0.5)
    for (shape, s, angle) in ((eq, 0.15, 0.001), (eq, 0.95, -1.2), (eq, 0.95, 3.1), (flat, 0.9, 0))
        place = map_flux(shape, s, angle)
        @test solovev_flux(shape, place.rho, angle).sflx ≈ s atol = 1e-10
        agree(polar(shape, place.r, place.z), (place.rho, angle); atol = 1e-13)
    end
    mesh = flux_surface_mesh(eq; ns = 3, nt = 4)
    @test size(mesh.r) == size(mesh.z) == (3, 5)
    @test mesh.r[2, 3] == map_flux(eq, mesh.s[2], mesh.theta[3]).r
    # On the inboard midplane R² = R₀² (1 − 2s·iaspr). A search
    # beyond the cylindrical axis can instead find a reflected root.
    tall = SolovevEquilibrium(; b0 = 5, r0 = 1, q0 = 1, iaspr = 0.45, elong = 3.5)
    @test map_flux(tall, 0.8, pi).r ≈ sqrt(1 - 2 * 0.8 * tall.iaspr) atol = 1e-11
    @test all(>(0), flux_surface_mesh(tall; ns = 8, nt = 16).r)
    @test_throws "no positive major radius" map_flux(tall, 1.2, pi)
    # The search passes a region where the function has no value, and bisects a jump.
    @test R._fzero_near(x -> x < 0 ? NaN : x - 1, 0.5) ≈ 1 atol = 1e-10
    @test R._brent(x -> x < 1 / 3 ? -1.0 : 2.0, 0.0, 1.0) ≈ 1 / 3 atol = 1e-10
end

@testset "The magnetic field and its local axes" begin
    eq = CMOD.eq
    basis = [Symbol(:e, a, :e, c) for a in "nbp", c in "rfz"]
    # The normal of a flux surface has no toroidal component.
    parts = setdiff(basis, [:enef])
    for k in points("magnetic")
        field = @inferred magnetic_geometry(eq, value("solovev/$k/rho"), value("solovev/$k/theta"))
        compare(names; options...) = agree(
            [getproperty(field, Symbol(name)) for name in names],
            [value("magnetic/$k/$name") for name in names];
            options...,
        )
        compare(["b"; "dbds"; "dbdt"; "bp"; string.(parts)]; rtol = 1e-7, atol = 1e-9)
        # MATLAB takes these derivatives from differences, whose rounding errors are larger.
        rates = ["d$name$d" for name in parts for d in ("dr", "dz")]
        compare(rates; rtol = 1e-4, atol = 1e-4)
        compare(["dbds2", "dbdst", "dbdt2"]; rtol = 0.3, atol = 1.0)
        frame = [getproperty(field, name) for name in basis]
        @test frame * frame' ≈ I rtol = 1e-12
    end
    # The second derivatives of the axes are slopes of the first ones.
    place = (0.58, -0.12)
    geometry(r, z) = magnetic_geometry(eq, polar(eq, r, z)...)
    for name in parts, d in ("dr", "dz")
        found = slopes((r, z) -> getproperty(geometry(r, z), Symbol(:d, name, d)), place, 1e-6)
        names = d == "dr" ? ("dr2", "drz") : ("drz", "dz2")
        expected = [getproperty(geometry(place...), Symbol(:d, name, n)) for n in names]
        agree(found, expected; rtol = 1e-3, atol = 1e-4)
    end
end

@testset "The derivatives of the field strength at scale $scale" for (scale, elong) in (
    (1e-3, 0.7),
    (1.0, 1.6),
    (1e3, 2.3),
)
    # Differences with 256 bits leave no visible error of truncation or rounding.
    eq = SolovevEquilibrium(; b0 = 7.9, r0 = 0.67 * scale, q0 = 2.0, iaspr = 0.22 / 0.67, elong)
    setprecision(BigFloat, 256) do
        r0, b0, tall = big(eq.r0), big(eq.b0), big(eq.elong)^2
        flux = big(eq.psin) / (big(eq.iaspr) * r0^2)^2
        function strength(r, z)
            along_r, along_z = flux * r * (2z^2 / tall + r^2 - r0^2), 2flux * r^2 * z / tall
            return sqrt((b0 * r0)^2 + along_r^2 + along_z^2) / r
        end
        h = r0 / big(10)^20
        for (part, angle) in ((0.1, 0.0), (0.15, 0.7), (0.2, -1.2), (1e-6, 2.0))
            place = big.(R._sol_coords(eq, eq.r0 * part, angle))
            first_ones = slopes(strength, place, h)
            along_r = slopes((r, z) -> slopes(strength, (r, z), h)[1], place, h)
            along_z = slopes((r, z) -> slopes(strength, (r, z), h)[2], place, h)
            found = R._dmagnetic(eq, eq.r0 * part, angle)
            units = eq.b0 ./ (eq.r0, eq.r0, eq.r0^2, eq.r0^2, eq.r0^2)
            expected = (first_ones..., along_r..., along_z[2])
            agree(found[1:5] ./ units, Float64.(expected ./ units); rtol = 1e-12, atol = 1e-12)
        end
    end
end

# Independent eigenvalue in the original Stix form. Resolve the cancellation
# with 256 bits. Construct the field and parallel projection in cylindrical
# coordinates directly from ψ, including the sign of both poloidal components.
function stix_eigenvalue(p, (r, z, kr, kz, om, kf))
    eq, c = p.eq, p.cnst
    r0, tall = big(eq.r0), big(eq.elong)^2
    factor = big(eq.psin) / (big(eq.iaspr) * r0^2)^2
    s2 = factor * (r^2 * z^2 / tall + (r^2 - r0^2)^2 / 4) / eq.psin
    br = 2factor * r * z / tall
    bz = -factor * (r^2 - r0^2 + 2z^2 / tall)
    bf = big(eq.b0) * r0 / r
    b = sqrt(br^2 + bz^2 + bf^2)
    parallel = (c.c / om * (kr * br + kz * bz + kf * bf) / b)^2
    transverse = (c.c / om)^2 * (kr^2 + kz^2 + kf^2) - parallel
    S, D, P = one(r), zero(r), one(r)
    for i in eachindex(p.amass)
        n = p.n0[i] * (1 - p.na[i] * s2)^p.nb[i]
        q, m = big(c.e) * p.acharge[i], big(c.mp) * p.amass[i]
        oc = q * b / m
        term = n * q^2 / (m * c.eps0 * (oc^2 - om^2))
        S += term
        D += oc / om * term
        P -= n * q^2 / (m * c.eps0 * om^2)
    end
    middle = parallel + transverse / 2 - S
    width = hypot(D, transverse / 2)
    transverse_root = middle - sign(middle) * width
    p.model === :cld2x2 && return transverse_root
    # In these high-density test plasmas the longitudinal correction is
    # less than one. Bisect the unscaled three-component determinant.
    function determinant(u)
        a, b = parallel - S - u, parallel + transverse - S - u
        return (a * b - D^2) * (transverse - P - u) - transverse * parallel * b
    end
    lo, hi = transverse_root - 1, transverse_root + 1
    below = signbit(determinant(lo))
    @assert below != signbit(determinant(hi))
    for _ = 1:200
        mid = (lo + hi) / 2
        if signbit(determinant(mid)) == below
            lo = mid
        else
            hi = mid
        end
    end
    return (lo + hi) / 2
end

@testset "The finite eigenvalue on both sides of ion cyclotron resonance" begin
    # The first point is on the live annular feedback trajectory. Reversing
    # all charges swaps the circular basis. Two deuterium populations share
    # the same pole and must contribute their full density.
    setprecision(BigFloat, 256) do
        for sign in (-1, 1), radius in (0.6724632700801917, 0.67246)
            p = changed(;
                freq = 60e6,
                amass = [1 / 1836, 2.0, 2.0],
                acharge = sign .* [-1.0, 1.0, 1.0],
                n0 = [1e20, 3e19, 7e19],
                na = fill(0.9, 3),
                nb = ones(3),
            )
            y = (radius, 0.001054803407695485, -27.70308408478688, -0.4497908574149666)
            core = R._disp_core(p, y...; need1st = true, need2nd = true)
            @test (core.st.omc[2] * sign < p.omega) == (radius > 0.67246)
            x = big.((y..., p.omega, p.kphi))
            f(v) = stix_eigenvalue(p, v)
            h = big(2.0)^(-60)
            derivative(g, v, i) = slope(t -> g(Base.setindex(v, t, i)), v[i], h * max(1, abs(v[i])))
            @test dispersion_U(p, y) ≈ f(x) atol = 1e-8
            gradient = [derivative(f, x, i) for i = 1:6]
            agree([core.dU_vec[2:5]; core.dU_vec[1]; core.dUdkf], gradient; rtol = 1e-8)
            hessian = [derivative(v -> derivative(f, v, i), x, j) for i = 1:4, j = 1:4]
            @test issymmetric(core.dU_mat)
            agree(core.dU_mat, hessian; rtol = 1e-8, atol = 1e-8)
            # Test both derivatives of the complete tensor at the same
            # points. Differencing the unscaled determinant in Float64
            # loses the finite root and can break Hessian symmetry.
            complete = changed(; model = :cld3x3, p.freq, p.amass, p.acharge, p.n0, p.na, p.nb)
            full = R._disp_core(complete, y...; need1st = true, need2nd = true)
            g(v) = stix_eigenvalue(complete, v)
            @test full.U ≈ g(x) atol = 1e-8
            slopes3 = [derivative(g, x, i) for i = 1:6]
            agree([full.dU_vec[2:5]; full.dU_vec[1]; full.dUdkf], slopes3; rtol = 1e-8)
            curvature = [derivative(v -> derivative(g, v, i), x, j) for i = 1:4, j = 1:4]
            @test issymmetric(full.dU_mat)
            agree(full.dU_mat, curvature; rtol = 1e-8, atol = 1e-8)
            # Equal masses and opposite charges give D = 0. Neither circular
            # component is isolated, even though both are close to resonance.
            p.amass[1] = 2.0
            pair = R._disp_core(p, y...; need1st = true, need2nd = true)
            @test pair.U ≈ f(x) rtol = 1e-8
            @test all(isfinite, pair.dU_vec) && all(isfinite, pair.dU_mat)
        end
    end
end

@testset "The dispersion relation" begin
    for k in points("disp_eig")
        y = reference("disp_eig/$k/y")
        agree(dispersion_U(CMOD, y), value("disp_eig/$k/U"); rtol = 1e-6, atol = 1e-8)
        agree(dispersion_U(FULL, y), value("disp_eig_3x3/$k/U"); rtol = 1e-6, atol = 1e-8)
        monitors = conversion_monitors(CMOD, y)
        @test iszero(monitors.mon1)
        agree(monitors.mon2, reference("disp_eig/$k/mon")[2]; rtol = 1e-6)
        rates = reference("disp_eig/$k/trj")
        agree(trajectory_rhs(CMOD, y), rates; rtol = 1e-4, atol = 1e-6 * maximum(abs, rates))
    end
    # A small step of the place in meters and of the wave number in 1/m.
    y, steps = [0.8, 0.05, -31.5, 5.0], (1e-7, 1e-7, 1e-4, 1e-4)
    along(f, i, h) = slope(x -> f([j == i ? x : y[j] for j = 1:4]), y[i], h)
    for problem in (CMOD, FULL)
        core = R._disp_core(problem, y...)
        axis = polarization(problem, y)
        @test norm(axis) ≈ 1 rtol = 1e-12
        @test norm(core.DD * axis - core.U * axis) <= 1e-10 * maximum(abs, core.DD)
        # The ray moves along (dU/dkr, dU/dkz, -dU/dr, -dU/dz).
        gradient = [along(z -> dispersion_U(problem, z), i, steps[i]) for i = 1:4]
        rates = trajectory_rhs(problem, y)
        agree(rates, [gradient[3:4]; -gradient[1:2]]; rtol = 2e-5, atol = 1e-8)
        # Neighbouring rays separate by the slopes of these rates.
        tangent = trajectory_rhs(problem, [y; vec(Matrix(1.0I, 4, 4))])
        @test tangent[1:4] == rates
        for i = 1:4
            column = along(z -> trajectory_rhs(problem, z), i, 10 * steps[i])
            limit = 1e-6 * maximum(abs, column)
            agree(tangent[(4i+1):(4i+4)], column; rtol = 5e-3, atol = limit)
        end
    end
    frequency(x) = dispersion_U(changed(; freq = x), y)
    expected = slope(frequency, CMOD.freq, 1e-7 * CMOD.freq) / 2pi
    @test dUdomega(CMOD, y) ≈ expected rtol = 1e-5
    # On the magnetic axis the density has no slope.
    axis = plasma_profiles(CMOD, 0)
    @test all(iszero, axis.dLNnds) && axis.dLNnds2 == -2 .* CMOD.na .* CMOD.nb
    # Every species of a plasma with two species has its own cyclotron frequency.
    two = changed(; (name => getfield(CMOD, name)[1:2] for name in SPECIES)...)
    deuterium = cyclotron_frequencies(CMOD, 0.75, 0.0)[2:2]
    @test cyclotron_frequencies(two, 0.75, 0.0) == deuterium
end

@testset "The gamma function of a complex number" begin
    parts = map(name -> reference("cgamma/$name"), ("z_re", "z_im", "g_re", "g_im"))
    for (x, y, expected...) in zip(parts...)
        # The reference has no number at the poles.
        any(isnan, expected) && continue
        agree(reim(cgamma(complex(x, y))), expected; rtol = 1e-9, atol = 1e-12)
    end
    @test cgamma(5) ≈ 24 rtol = 1e-12
    @test cgamma(1 / 2) ≈ sqrt(pi) rtol = 1e-12
    @test abs2(cgamma(2.7im)) ≈ pi / (2.7 * sinh(2.7pi)) rtol = 1e-11
    @test cgamma(-1.4 - 2.2im) ≈ conj(cgamma(-0.4 + 2.2im) / (-1.4 + 2.2im)) rtol = 1e-10
end

@testset "A ray stays on the dispersion surface" begin
    agree(START, reference("launch/y0"); rtol = 1e-9, atol = 1e-10)
    # A launch keeps the given poloidal mode number.
    y = launch_ray(CMOD; LAUNCH..., theta = 0.5, m = 1)
    rho, angle = polar(CMOD.eq, y[1], y[2])
    @test -rho * (y[3] * sin(angle) + y[4] * cos(angle)) ≈ 1 rtol = 1e-10
    @test abs(dispersion_U(CMOD, START)) < 1e-8 && abs(dispersion_U(CMOD, y)) < 1e-8
    # MATLAB stored one place after the other.
    total = Int(value("ray/npts"))
    places = reshape(reference("ray/y"), 4, total)
    for i in (total ÷ 2, total)
        ray = integrate_ray(CMOD, START, 0, reference("ray/t")[i]; detect_conversion = false)
        @test ray.status === :end_of_span
        errors = abs.(ray.y[:, end] .- places[:, i]) ./ [1e-5, 1e-5, 1e-3, 1e-3]
        @test all(<=(1), errors)
        @test maximum(y -> abs(dispersion_U(CMOD, y)), eachcol(ray.y)) < 1e-4
    end
end

@testset "A change of the closest eigenvalue cannot launch a ray" begin
    # At θ = 2 the original sign search stopped between eigenvalues
    # near −426 and +426. A propagating branch also exists here.
    for problem in (CMOD, FULL)
        launch = (; LAUNCH..., theta = 2.0)
        y = launch_ray(problem; launch...)
        @test abs(dispersion_U(problem, y)) < 1e-8
        core = R._disp_core(problem, y...)
        @test norm(core.DD * core.pol) < 1e-8
        if problem === CMOD
            @test abs(stix_eigenvalue(problem, big.((y..., problem.omega, problem.kphi)))) < 1e-8
        end
        ray = trace_rays(problem; launch..., sigma_span = 1e-5, amplitude = true)
        wave = only(ray.amplitude)
        @test wave.status === :end_of_span && wave.y[:, 1] == y
        @test 0 < sum(wave.dep[:, end]) < 1
        @test maximum(p -> abs(dispersion_U(problem, p)), eachcol(wave.y)) < 1e-4
        # Across this stop band the nearest-eigenvalue sign also changes,
        # but the requested inward branch does not bracket a wave.
        stop = (; LAUNCH..., s = 0.7, theta = 3.0)
        @test_throws ArgumentError launch_ray(problem; stop...)
    end
end

@testset "An inward launch cannot select an outward wave or a numerical zero" begin
    for model in (:cld2x2, :cld3x3)
        problem = cmod_parameters(; model, kphi = -30.0)
        # The nearest root on the other side of kρ = 0 is a real
        # wave at kρ ≈ +90. The inward interval has no bracket.
        @test_throws ArgumentError launch_ray(problem; LAUNCH..., theta = 2.0, m = -2)
        reflected = [-0.75, 0.002, -31.5, 0.0]
        @test_throws "positive major radius" adjust_to_dispersion(problem, reflected)
        @test integrate_ray(problem, reflected, 0, 1e-5).status == :left_domain
        wave = integrate_ray_amplitude(problem, reflected, zeros(2, 2), 0, 1e-5)
        @test wave.status == :left_domain && all(iszero, wave.dep)
    end
    # At large |N| the longitudinal eigenvalue of the rounded tensor
    # can vanish. Rebuild the tensor with enough precision to retain
    # all plasma terms in the vacuum cancellation.
    position = map_flux(FULL.eq, 0.4, 3.0)
    k = -7.592502249940127e9
    y = (position.r, position.z, k * cos(3.0), -k * sin(3.0))
    core = R._disp_core(FULL, y...)
    S, D, P = big.((core.st.S, core.st.D, core.st.P))
    n, b, p = big.((core.Nn, core.Nb, core.Np))
    matrix = [
        b^2+p^2-S (-n*b-im*D) (-n*p)
        (-n*b+im*D) n^2+p^2-S (-b*p)
        (-n*p) (-b*p) n^2+b^2-P
    ]
    @test abs(det(matrix)) / (n^2 + b^2 + p^2)^2 > 100
    @test !R._launch_on_surface(FULL, core, k)
    # In the transverse problem the expanding search skips both roots
    # between kρ = -95 and +280. The interval from the initial guess to
    # zero contains just the inward root of the Stix determinant.
    transverse = launch_ray(CMOD; LAUNCH..., theta = 3.0, kr = -1000.0)
    @test transverse[3] * cos(3.0) - transverse[4] * sin(3.0) ≈ -19.930895908048 atol = 1e-8
    @test abs(stix_eigenvalue(CMOD, big.((transverse..., CMOD.omega, CMOD.kphi)))) < 1e-8
    launch = launch_ray(FULL; LAUNCH..., theta = 3.0, kr = -1000.0)
    @test launch[3] * cos(3.0) - launch[4] * sin(3.0) ≈ -19.931735333729 atol = 1e-8
    fixed = R._disp_core(FULL, launch...)
    @test abs(fixed.U) < 1e-8 && norm(fixed.DD * fixed.pol) < 1e-8

    # A genuine large-index branch must stay near its original root.
    # An independent 70-digit Stix determinant gives kρ ≈ −4390.18.
    high = cmod_parameters(; model = :cld3x3, kphi = -5.0)
    y = launch_ray(high; LAUNCH..., theta = 2.0, kr = -4390.2, m = -2)
    @test y[3] * cos(2.0) - y[4] * sin(2.0) ≈ -4390.183861936098 atol = 1e-5
end

@testset "A ray stops where it cannot go on" begin
    outside = [CMOD.eq.r0 + 1.3 * rho_edge(CMOD.eq), 0, -31.5, 0]
    coarse = (initial_step = 2e-4, rtol = 1e-12, atol = 1e-14, max_steps = 1)
    plane = zeros(2, 2)
    for (y, span, options, status) in (
        (START, 1e-8, (;), :end_of_span),
        (START, 5e-2, coarse, :max_steps),
        (outside, 1e-3, (;), :left_domain),
    )
        ray = integrate_ray(CMOD, y, 0, span; detect_conversion = false, options...)
        wave = integrate_ray_amplitude(CMOD, y, plane, 0, span; options...)
        @test ray.status === wave.status === status
        @test size(ray.y, 2) == length(ray.sigma) && size(wave.y, 2) == length(wave.sigma)
        @test (length(ray.sigma) > 1) == (status === :end_of_span)
        status === :end_of_span && @test ray.sigma[end] ≈ span rtol = 1e-6
    end
end

@testset "A trial step that leaves the plasma does not end the ray" begin
    # The first trial step is as long as the whole way, which is wider than the plasma. The ray
    # must still take the same way as with a short first step.
    label(y) = solovev_flux(CMOD.eq, polar(CMOD.eq, y[1], y[2])...).sflx
    span, plane = 3e-2, zeros(2, 2)
    # The wave with a negative wave number travels inwards. The other one turns before the edge.
    for kr in (-31.5, 31.5)
        start = launch_ray(CMOD; LAUNCH..., kr)
        ray(; options...) =
            integrate_ray(CMOD, start, 0, span; detect_conversion = false, options...)
        wave(; options...) =
            integrate_ray_amplitude(CMOD, start, plane, 0, span; damping = false, options...)
        for trace in (ray, wave)
            short, long = trace(), trace(; initial_step = span)
            @test long.status === short.status === :end_of_span
            @test long.sigma[end] ≈ short.sigma[end] rtol = 1e-4
            @test long.y[:, end] ≈ short.y[:, end] rtol = 1e-4
            @test 0 < maximum(label, eachcol(long.y)) < 1
        end
    end
end

@testset "A ray that leaves the plasma ends at its edge" begin
    # The temperature of this plasma ends at s = 0.45. It does not act on the ray.
    label(y) = solovev_flux(CMOD.eq, polar(CMOD.eq, y[1], y[2])...).sflx
    small, span, plane = changed(; ta = fill(1 / 0.45^2, 3)), 3e-2, zeros(2, 2)
    start = launch_ray(CMOD; LAUNCH..., kr = 31.5)
    ray(plasma, span; options...) =
        integrate_ray(plasma, start, 0, span; detect_conversion = false, options...)
    wave(plasma, span; options...) =
        integrate_ray_amplitude(plasma, start, plane, 0, span; damping = false, options...)
    for trace in (ray, wave), options in ((;), (; initial_step = span))
        short = trace(small, span; options...)
        @test short.status === :left_domain
        @test label(short.y[:, end]) ≈ 0.45 atol = 1e-5
        whole = trace(CMOD, short.sigma[end])
        @test short.y[:, end] ≈ whole.y[:, end] rtol = 1e-5
    end
end

@testset "A wave converts into another one" begin
    # The determinant, its slopes and the crossing point from MATLAB. Its signs are opposite.
    velocity, bend = reference("dispertok_zdot"), reference("dispertok_zddot")
    area = abs(dot(velocity[1:2], bend[3:4]) - dot(velocity[3:4], bend[1:2]))
    for k in points("dispertok")
        y, name = reference("dispertok/$k/y"), "dispertok/$k"
        core = R._detU_core(CMOD, Tuple(y); need2nd = true)
        agree(core.U, value("$name/Dsp"); rtol = 1e-8)
        agree(msw_dispersion(CMOD, y), value("$name/Msw"); rtol = 1e-8)
        agree(cyclotron_frequencies(CMOD, y[1], y[2]), reference("$name/Frq"); rtol = 1e-9)
        rates = (-core.dUdkr, -core.dUdkz, core.dUdr, core.dUdz)
        agree(rates, reference("$name/Trj")[1:4]; rtol = 1e-6)
        crossing = R._osculating(core, velocity ./ sqrt(area), bend ./ sqrt(area))
        expected = reference("$name/Mon")
        agree(log(abs(core.V)), expected[2]; rtol = 1e-9)
        agree(crossing.eta2, expected[3]; rtol = 1e-8)
        agree((y.+2 .* crossing.zinzst)[[1, 3]], expected[4:5]; rtol = 1e-7)
        saddle = reference("$name/Sdl")[1:4]
        limit = 1e-7 * maximum(abs, saddle[3:4])
        agree(y .+ crossing.zinzst, saddle; rtol = 1e-7, atol = limit)
    end
    # MATLAB iterates the polarization to a tolerance of 1e-4.
    saddle, incoming = Tuple(reference("conversion/zst")), Tuple(reference("conversion/y0"))
    found = R._conversion_coefficients(CMOD, saddle, incoming)
    factor = complex(value("conversion/beta_re"), value("conversion/beta_im"))
    agree((found.tau, abs(found.beta)), (value("conversion/tau"), abs(factor)); rtol = 1e-5)
    # The sign of an eigenvector is free.
    @test abs(rem(angle(found.beta) - angle(factor), pi, RoundNearest)) < 1e-4
    transmitted = reference("conversion/ytrs")
    limit = 1e-8 * maximum(abs, transmitted[3:4])
    agree(found.transmitted, transmitted; rtol = 1e-6, atol = limit)

    # The determinant with three components is the product of the eigenvalues.
    core = R._detU_core(FULL, (0.8, 0.05, -31.5, 5.0))
    @test core.U ≈ prod(eigvals(Hermitian(core.DD))) rtol = 1e-12
    rates = map(G -> R._detU_directional(core.DD, G), core.G)
    agree((core.dUdr, core.dUdz, core.dUdkr, core.dUdkz), rates; rtol = 1e-10, atol = 1e-10)
    # The curvature of the determinant over the wave numbers is the slope of its slopes.
    for problem in (CMOD, FULL)
        determinant(kr, kz) = R._detU_core(problem, (0.8, 0.05, kr, kz); need2nd = true)
        found = determinant(-31.5, 5.0).T2[3:4, 3:4]
        for (j, name) in enumerate((:dUdkr, :dUdkz))
            bends = slopes((kr, kz) -> getproperty(determinant(kr, kz), name), (-31.5, 5.0), 1e-3)
            agree(found[:, j], bends; rtol = 1e-7, atol = 1e-7 * maximum(abs, found))
        end
    end
    # The front of the new wave follows its dispersion surface and fits the front of the old one.
    old, before, after = [2.0 0.5; 0.5 -1.0], [1.0, -2.0, 0.5, 3.0], [0.7, 1.1, -2.0, 0.4]
    front = R._slam_matching(old, before, after)
    turned = [0 1; -1 0] * (after[1:2] + old * after[3:4])
    @test front ≈ front' rtol = 1e-14
    @test front * after[3:4] ≈ -after[1:2] rtol = 1e-13
    @test dot(before[1:2] + front * before[3:4], turned) ≈ 0 atol = 1e-12
    @test R._slam_matching(old, before, [after[1:2]; 0; 0]) == old
    # With three components the ray watches the sum of the products of two eigenvalues.
    a, b, c = eigvals(Hermitian(core.DD))
    monitor = conversion_monitors(FULL, [0.8, 0.05, -31.5, 5.0]).mon2
    @test monitor ≈ abs(a * b + b * c + c * a) rtol = 1e-10
    # The iteration does not settle for this matrix.
    @test abs.(R._power_iterate(ComplexF64[2 0; 0 1])) ≈ [1, 0] atol = 1e-12

    splits = map((CMOD, FULL)) do problem
        result = trace_rays(problem; LAUNCH..., sigma_span = 2e-2)
        @test !isempty(result.conversions)
        @test length(result.rays) == 1 + length(result.conversions)
        for (j, (; ray, sigma, conversion)) in enumerate(result.conversions)
            @test is_valid(conversion)
            # The new ray starts at the same time on the other side of the crossing.
            child = result.rays[j+1]
            @test child.parent == ray && child.sigma[1] == sigma
            @test child.y[:, 1] == collect(conversion.transmitted)
            direction = collect(conversion.saddle) - collect(conversion.incoming)
            @test dot(child.y[:, 1] - collect(conversion.saddle), direction) > 0
            far = problem === CMOD ? 1 : abs(dispersion_U(problem, child.y[:, 1] .* 1.05))
            @test abs(dispersion_U(problem, child.y[:, 1])) < 1e-3 * far
            # Both waves together carry the energy of the first one.
            @test 0 < conversion.tau < 1
            @test abs2(conversion.beta) + conversion.tau^2 ≈ 1 rtol = 1e-10
        end
        return first(result.conversions).conversion
    end
    # The conversion analysis takes real vectors, including those from
    # an independent high-precision calculation of the incident orbit.
    for problem in (CMOD, FULL)
        start = launch_ray(problem; LAUNCH...)
        event = integrate_ray(problem, start, 0, 2e-2)
        point = event.y[:, end]
        original = analyze_conversion(problem, point, event.zdot, event.zddot)
        wide = analyze_conversion(problem, big.(point), big.(event.zdot), big.(event.zddot))
        @test is_valid(wide) && wide.transmitted == original.transmitted
        @test (wide.eta2, wide.tau, wide.beta) == (original.eta2, original.tau, original.beta)
    end
    # The electrostatic wave is far away, so it changes the numbers by a few percent.
    parts = map(c -> (c.tau, c.eta2, abs(c.beta)), splits)
    agree(parts...; rtol = 0.1)
    @test splits[1].saddle[1] ≈ splits[2].saddle[1] rtol = 1e-3
    whole = trace_rays(CMOD; LAUNCH..., max_conversions = 0)
    @test isempty(whole.conversions) && only(whole.rays).status === :end_of_span
    # A search that leaves the plasma finds no conversion.
    rim = [map_flux(CMOD.eq, 0.999, 0).r, 0, 30, 0]
    @test !is_valid(analyze_conversion(CMOD, rim, [1, 0, 0, 0], [0, 0, 1, 0]))
end

@testset "A zero midplane gradient contributes zero at large refractive index" begin
    plasma = changed(; model = :cld3x3, freq = 1e6, kphi = 0.0)
    core = R._detU_core(plasma, (0.77, 0.0, -31.5, 0.0); need2nd = true)
    @test norm(core.DD) > 1e9 && iszero(core.G[2])
    @test iszero(R._detU_directional(core.DD, core.G[2]))
    @test all(isfinite, core.T2)
    @test iszero(core.T2[2, [1, 3, 4]])
end

@testset "The polarization is independent of the near-null basis" begin
    V = ComplexF64[1 0; 0 0.6im; 0 0.8]
    G = ComplexF64[2.1 1+im; 1-im -1]
    p = R._conversion_polarization(G, V)
    physical = conj(V) * p
    @test G * p ≈ maximum(eigvals(Hermitian(G))) * p rtol = 1e-13
    @test norm(physical) ≈ 1 rtol = 1e-14
    for U in (ComplexF64[-1 0; 0 1], ComplexF64[0 im; 1 0], ComplexF64[3 4im; 4im 3] / 5)
        basis = V * U
        rotated = R._conversion_polarization(transpose(U) * G * conj(U), basis)
        @test conj(basis) * rotated ≈ physical rtol = 1e-13
    end

    # In a circular mode the transverse components have equal magnitude.
    # Check the phase against a second, linearly polarized mode.
    V = ComplexF64[1 0; 0 1; 0 0]
    circular = ComplexF64[1 im; -im 1]
    linear = ComplexF64[0 0; 0 1]
    for U in (ComplexF64[1 0; 0 1], ComplexF64[3 4im; 4im 3] / 5)
        basis = V * U
        mode(G) = R._conversion_polarization(transpose(U) * G * conj(U), basis)
        a, b = mode(circular), mode(linear)
        @test conj(basis) * a ≈ [1, -im, 0] / sqrt(2) rtol = 1e-13
        @test dot(a, b) ≈ im / sqrt(2) rtol = 1e-13
    end
end

@testset "An exactly equatorial ray can convert, $model" for model in (:cld2x2, :cld3x3)
    plasma = changed(; model, freq = 62e6, kphi = 0.0)
    launch = (; LAUNCH..., s = 0.55, theta = 0.0, sigma_span = 0.012, max_conversions = 1)
    # With kφ = 0 both Z and kZ stay zero at the saddle. Compare to
    # rays incident just above and below the symmetry plane.
    trace(theta) = trace_rays(plasma; launch..., theta)
    near = map(t -> only(trace(t).conversions).conversion, (-1e-8, 1e-8))
    wave = trace_rays(plasma; launch..., amplitude = true, W0 = [0.0 0; 0 -900.0], damping = false)
    split = only(wave.conversions).conversion
    @test is_valid(split) && 0.2 < split.tau^2 < 0.25
    @test all(
        iszero,
        (split.saddle[2], split.saddle[4], split.transmitted[2], split.transmitted[4]),
    )
    @test abs(dispersion_U(plasma, collect(split.transmitted))) <= 1e-8
    # At perpendicular incidence both models have the same transverse
    # dispersion relation. The nonzero transverse eigenvalue changes
    # sign across this crossing, selecting the other branch.
    function transverse(y)
        (; omp2, omc) = stix_elements(plasma, y[1], y[2])
        w = plasma.omega
        f = 1 - sum(omp2 ./ (w .* (w .+ omc)))
        g = 1 - sum(omp2 ./ (w .* (w .- omc)))
        index = (plasma.cnst.c * y[3] / w)^2
        return (; index, root = 2 * f * g / (f + g), gap = index - f - g)
    end
    child = transverse(split.transmitted)
    @test child.index ≈ child.root rtol = 1e-10
    @test child.gap * transverse(split.incoming).gap < 0
    for other in near
        @test split.tau ≈ other.tau rtol = 1e-7
        @test split.transmitted[1] ≈ other.transmitted[1] rtol = 1e-7
    end
    @test all(a -> a.status === :end_of_span, wave.amplitude)
    powers = map(a -> exp(last(a.lnP)), wave.amplitude)
    @test powers ≈ [abs2(split.beta), split.tau^2] rtol = 1e-12
    @test sum(powers) ≈ 1 rtol = 1e-12
    old = Base.ScopedValues.with(() -> trace(0.0), R._legacy_midplane_replay => true)
    @test isempty(old.conversions)
end

@testset "The first inward equatorial crossing, $model" for model in (:cld2x2, :cld3x3)
    plasma = changed(; model, freq = 62e6, kphi = 0.0)
    launch = (; LAUNCH..., s = 0.55, theta = 0.0)
    start = launch_ray(plasma; launch...)
    # Independent radial branch q = N⊥² = 2FG/(F+G), with F and G the
    # circular susceptibilities including vacuum. Minimize |q−F−G|,
    # times |q−P| for the third row. Integrate dR/(∂U/∂kR) to that
    # radius. These values use 256-bit arithmetic and Simpson quadrature.
    expected = if model === :cld2x2
        (0.000820576427005, 0.77025483089078, -10.867058675888)
    else
        (0.000793874844106, 0.77057669416311, -11.28517227488)
    end
    for tol in (1e-6, 1e-9), initial_step in (2e-9, 1e-5, 0.02)
        options = (; initial_step, rtol = tol, atol = tol / 10)
        ray = integrate_ray(plasma, start, 0, 0.02; options...)
        @test ray.status === :conversion_event && length(ray.sigma) > 15
        @test all(>(0), diff(ray.sigma)) && last(ray.mon2) < ray.mon2[end-1]
        agree((last(ray.sigma), ray.y[1, end], ray.y[3, end]), expected; rtol = 5tol)
    end
    # Start just outside the same physical minimum. Its monitor differs
    # from the antenna by less than the rounding of the Stix terms.
    surface = (expected[2]^2 - plasma.eq.r0^2) / (2 * plasma.eq.r0 * 0.22)
    for offset in (1e-9, 1e-10)
        incoming = launch_ray(plasma; launch..., s = surface + offset)
        event = integrate_ray(plasma, incoming, 0, 0.02)
        @test event.status === :conversion_event && length(event.sigma) > 15
        @test 0 < last(event.sigma) < 1e-9 && all(>(0), diff(event.sigma))
        @test event.y[1, end] ≈ expected[2] rtol = 1e-12
        @test event.y[3, end] ≈ expected[3] rtol = 1e-12
    end
    # The accepted step in the old method could go past the minimum
    # in fewer than 15 samples and select the outward crossing instead.
    old = Base.ScopedValues.with(R._legacy_monitor_replay => true) do
        integrate_ray(plasma, start, 0, 0.02)
    end
    @test old.status === :conversion_event && old.y[3, end] > 0
    # The transmitted ray crosses the magnetic axis. At Z = kZ = kφ = 0
    # its parallel wave number stays exactly zero on both sides.
    packet = (; launch..., sigma_span = 0.02, max_conversions = 1, amplitude = true)
    function trace(tol, damping; theta = 0.0)
        front = [0.0 0.0; 0.0 -900.0]
        trace_rays(plasma; packet..., theta, W0 = front, damping, rtol = tol, atol = tol / 10)
    end
    coarse, fine = trace(1e-6, false), trace(1e-9, true)
    for wave in (coarse, fine)
        split = only(wave.conversions).conversion
        @test split.incoming[3] < 0 && split.transmitted[3] < 0
        @test iszero(split.gdalf[4]) && iszero(split.gdlam[4])
        @test last(wave.rays[2].y[1, :]) < plasma.eq.r0
        @test all(wave.amplitude) do a
            a.status === :end_of_span &&
                last(a.sigma) == 0.02 &&
                all(iszero, a.y[[2, 4], :]) &&
                all(iszero, a.dep)
        end
        @test sum(a -> exp(last(a.lnP)), wave.amplitude) ≈ 1 atol = 2eps()
    end
    for (a, b) in zip(coarse.amplitude, fine.amplitude)
        @test !last(a.inkspace) && !last(b.inkspace)
        @test last(a.phase) ≈ last(b.phase) atol = 2e-5
        @test last(a.lnE2) ≈ last(b.lnE2) atol = 5e-4
    end
    above, below = trace(1e-8, false; theta = 1e-8), trace(1e-8, false; theta = -1e-8)
    for (a, b) in zip(above.amplitude, below.amplitude)
        @test a.status === b.status === :end_of_span
        @test last(a.lnE2) ≈ last(b.lnE2) atol = 1e-5
    end
end

@testset "A short interval after conversion still carries both waves" begin
    for model in (:cld2x2, :cld3x3)
        plasma = changed(; model, freq = 62e6, kphi = 0.0)
        launch = (; LAUNCH..., s = 0.55, theta = 0.0)
        start = launch_ray(plasma; launch...)
        # Millions of floating-point steps fit in this interval, although
        # one ten-millionth of it is smaller than the spacing at its start.
        a, b = 0.01, 0.01 + 1e-11
        for segment in (
            integrate_ray(plasma, start, a, b),
            integrate_ray_amplitude(plasma, start, zeros(2, 2), a, b),
        )
            @test segment.status === :end_of_span && last(segment.sigma) == b
            @test all(>(0), diff(segment.sigma))
            @test segment.y[:, end] ≈ start + (b - a) * trajectory_rhs(plasma, start) rtol = 1e-12
        end

        options = (; rtol = 1e-10, atol = 1e-11)
        event = integrate_ray(plasma, start, 0, 0.00085; options...)
        stop = last(event.sigma) + 2e-12
        result = trace_rays(
            plasma;
            launch...,
            options...,
            sigma_span = stop,
            max_conversions = 1,
            amplitude = true,
            W0 = zeros(2, 2),
        )
        @test length(result.conversions) == 1
        reached(ray) = ray.status === :end_of_span && last(ray.sigma) == stop
        @test all(reached, result.rays) && all(reached, result.amplitude)
        @test sum(a -> exp(last(a.lnP)), result.amplitude) ≈ 1 atol = 2eps()

        # End both geometric segments exactly at the split. Neither
        # daughter has taken a step, but each has already received its share.
        split = only(result.conversions)
        at_split = map(result.rays) do ray
            n = findfirst(==(split.sigma), ray.sigma)
            (; ray..., sigma = ray.sigma[1:n], y = ray.y[:, 1:n])
        end
        packets = R._amplitude_pass(
            plasma,
            at_split,
            result.conversions,
            start;
            W0 = zeros(2, 2),
            lnE20 = 0.0,
            phase0 = 0.0,
            damping = true,
            options...,
        )
        @test all(a -> last(a.sigma) == split.sigma, packets)
        @test exp(last(first(packets).lnP)) ≈ abs2(split.conversion.beta) atol = 2eps()
        @test sum(a -> exp(last(a.lnP)), packets) ≈ 1 atol = 2eps()
    end
end

@testset "Perpendicular launch on either midplane, $model" for model in (:cld2x2, :cld3x3)
    for (freq, theta) in ((62e6, π), (63e6, -π), (80e6, 2π))
        plasma = changed(; model, freq, kphi = 0.0)
        launch = (; LAUNCH..., s = 0.55, theta)
        start = launch_ray(plasma; launch...)
        @test iszero(start[2]) && iszero(start[4])
        @test (start[1] - plasma.eq.r0) * start[3] < 0
        front = [0.0 0.0; 0.0 -900.0]
        wave = integrate_ray_amplitude(plasma, start, front, 0, 0.02)
        @test wave.status === :end_of_span && last(wave.sigma) == 0.02
        @test all(iszero, wave.y[[2, 4], :]) && all(iszero, wave.dep)
        old = Base.ScopedValues.with(R._legacy_monitor_replay => true) do
            launch_ray(plasma; launch...)
        end
        @test old[2] == map_flux(plasma.eq, launch.s, theta).z != 0
        rounded = Base.ScopedValues.with(R._rounded_monitor_replay => true) do
            launch_ray(plasma; launch...)
        end
        # The first slope-based monitor kept the original flux position
        # but already evaluated the inner midplane field at zero sine.
        pos = map_flux(plasma.eq, launch.s, theta)
        @test rounded == adjust_to_dispersion(plasma, (pos.r, pos.z, launch.kr, launch.kz))
        @test rounded[1:3] == old[1:3]
        if abs(theta) == 2π
            @test rounded == old
        else
            @test iszero(rounded[4]) && !iszero(old[4])
        end
        @test !R._rounded_monitor_replay[]
        # A large binary multiple of the rounded value of π can be far
        # from either equatorial plane when treated as radians.
        large = ldexp(Float64(π), 50)
        @test launch_ray(plasma; launch..., theta = large)[2] ==
              map_flux(plasma.eq, launch.s, large).z !=
              0
        @test !R._legacy_monitor_replay[]
        @test !iszero(launch_ray(plasma; launch..., theta = nextfloat(Float64(theta)))[2])
    end
end

@testset "Dispersion curvature near the magnetic axis" begin
    # A transmitted 63 MHz ray passes within 32 μm of the axis.
    # Differentiate the characteristic polynomial in cylindrical
    # coordinates with 256-bit centered differences at this stage.
    p = changed(; model = :cld3x3, freq = 63e6, kphi = 0.0)
    y = [0.6700009146441269, -3.115490410706152e-5, -31.854261105475768, 0.02436525269888976]
    H = R._disp_core(p, y...; need1st = true, need2nd = true).dU_mat
    @test H == transpose(H)
    agree(
        (H[1, 1], H[1, 2], H[2, 2]),
        (41777.79076567582, -1.9155953677473687, 17564.115936239818);
        rtol = 1e-10,
    )
    function damped(theta)
        tr = trace_rays(
            p;
            LAUNCH...,
            theta,
            s = 0.55,
            sigma_span = 0.020,
            max_conversions = 1,
            amplitude = true,
            W0 = [0.0 0.0; 0.0 -900.0],
            damping = true,
        )
        @test all(a -> a.status === :end_of_span, tr.amplitude)
        return sum(tr.amplitude[2].dep[:, end])
    end
    @test damped(0.001) ≈ damped(-0.001) rtol = 1e-8
end

# The matrix by which small shifts of the start change the end of a ray, from Runge-Kutta steps.
function tangent_map(span, steps)
    u, h = [START; vec(Matrix(1.0I, 4, 4))], span / steps
    rate(u) = trajectory_rhs(CMOD, u)
    for _ = 1:steps
        a = rate(u)
        b = rate(u .+ h / 2 .* a)
        c = rate(u .+ h / 2 .* b)
        d = rate(u .+ h .* c)
        u = u .+ h / 6 .* (a .+ 2 .* b .+ 2 .* c .+ d)
    end
    return reshape(u[5:20], 4, 4)
end
square(W) = [W[1] W[2]; W[2] W[3]]

@testset "The wave front bends as the neighbouring rays do" begin
    # The second wave passes a focus, near which it is described by its wave numbers.
    for (front, span, steps, limits) in (
        ([50.0 5.0; 5.0 30.0], 2e-3, 1000, (1e-4, 1e-6)),
        ([-2500.0 0.0; 0.0 -2500.0], 6e-3, 3000, (1e-3, 1e-2)),
    )
        wave = integrate_ray_amplitude(CMOD, START, front, 0, span; damping = false)
        @test wave.status === :end_of_span
        @test (wave.nmaslov > 0) == (front[1] < 0)
        S = tangent_map(span, steps)
        spread = S[1:2, 1:2] + S[1:2, 3:4] * front
        expected = (S[3:4, 1:2] + S[3:4, 3:4] * front) / spread
        found, power = square(wave.W[:, end]), wave.lnE2[end]
        if wave.inkspace[end]
            power -= 2log(2pi) + log(abs(det(found)))
            found = inv(found)
        end
        @test maximum(abs, found .- expected) <= limits[1] * maximum(abs, expected)
        @test power ≈ -log(abs(det(spread))) atol = limits[2]
        @test all(iszero, wave.lnP) && all(iszero, wave.dep)
    end
    # The front of the antenna follows the flux surface, and the wave stays on the
    # dispersion surface along it.
    front = antenna_focusing(CMOD, START)
    flux = solovev_flux(CMOD.eq, polar(CMOD.eq, START[1], START[2])...; order = 1)
    tangent, rates = [-flux.dsdz, flux.dsdr], trajectory_rhs(CMOD, START)
    @test front == front'
    @test abs(dot(tangent, front, tangent)) <= 1e-10 * norm(front) * norm(tangent)^2
    @test front * rates[1:2] ≈ rates[3:4] rtol = 1e-6
end

@testset "Changing representation and back preserves the phase" begin
    for direction in (-1, 1)
        # An anisotropic wave front exceeds the switching threshold in both
        # representations. Two tiny steps give one switch each way with no
        # physical focus in between.
        front = direction .* [4000.0 0.0; 0.0 8.0]
        wave(limit) = integrate_ray_amplitude(
            CMOD,
            START,
            front,
            0,
            6e-10;
            damping = false,
            initial_step = 1e-10,
            wmax_x = limit,
        )
        plain, switched = wave(1e4), wave(3e3)
        @test plain.status === switched.status === :end_of_span
        @test plain.nmaslov == 0 && switched.nmaslov == 2
        @test switched.inkspace == [false, true, false]
        @test switched.sigma == plain.sigma
        xk = dot(switched.y[1:2, 2], switched.y[3:4, 2])
        @test switched.phase[2] ≈ plain.phase[2] + direction * pi / 2 - xk atol = 1e-13
        @test switched.phase[end] ≈ plain.phase[end] atol = 1e-13
        @test switched.lnE2[end] ≈ plain.lnE2[end] atol = 1e-13
        @test switched.W[:, end] ≈ plain.W[:, end] rtol = 1e-13
    end
end

@testset "Two exceeded limits need not consume the Maslov budget" begin
    # The reciprocal tensor has norm 0.125 m², over twelve times its
    # limit. The x-space tensor exceeds its own limit by just a third.
    function packet(; wmax_x = 3000.0, max_maslov = 8)
        integrate_ray_amplitude(
            CMOD,
            START,
            [4000.0 0.0; 0.0 8.0],
            0,
            1e-6;
            initial_step = 1e-13,
            damping = false,
            wmax_x,
            max_maslov,
        )
    end
    old = Base.ScopedValues.with(packet, R._legacy_monitor_replay => true)
    @test old.status === :caustic_failure && old.nmaslov == 8
    current, direct = packet(), packet(; wmax_x = 1e4)
    @test current.status === direct.status === :end_of_span
    @test current.nmaslov == 2 && !last(current.inkspace)
    @test last(current.phase) ≈ last(direct.phase) atol = 1e-11
    @test last(current.lnE2) ≈ last(direct.lnE2) atol = 1e-11
    @test current.W[:, end] ≈ direct.W[:, end] rtol = 1e-11
    @test packet(; max_maslov = 1).status === :caustic_failure
end

@testset "The plasma takes the power that the wave loses" begin
    # At one point the species gain what the wave loses. A cold plasma takes nothing.
    state = [START; 10; 1; 5; -0.3; 0; 0; 0; 0; -0.7]
    rates, free = R._amp_rhs(CMOD, state, false, true), R._amp_rhs(CMOD, state, false, false)
    @test sum(rates[10:12]) ≈ -rates[13] * exp(-0.7) rtol = 1e-12
    @test rates[13] ≈ rates[8] - free[8] rtol = 1e-12
    @test rates[13] < 0 == free[13]
    cold = changed(; t0 = zeros(3))
    @test all(iszero, R._amp_rhs(cold, state, false, true)[10:13])
    # A passive zero-charge row has no inertia in the charged fluid
    # and neither damps nor receives any of the wave's power.
    row(k) = k === :acharge ? 0.0 : getproperty(CMOD, k)[2]
    passive = changed(; (k => [getproperty(CMOD, k); row(k)] for k in SPECIES)...)
    @test stix_elements(passive, START[1], START[2]).caoc2 ==
          stix_elements(CMOD, START[1], START[2]).caoc2
    @test msw_dispersion(passive, START) == msw_dispersion(CMOD, START)
    extra = R._amp_rhs(passive, [state[1:end-1]; 0; state[end]], false, true)
    @test extra[1:12] == rates[1:12] && extra[13] == 0 && extra[14] == rates[13]

    plane, focused = zeros(2, 2), [-2500.0 0.0; 0.0 -2500.0]
    wave(front; options...) = integrate_ray_amplitude(CMOD, START, front, 0, 8e-3; options...)
    damped, free = wave(plane), wave(plane; damping = false)
    # Damping and focusing change the amplitude independently.
    @test damped.lnE2[end] - free.lnE2[end] ≈ damped.lnP[end] rtol = 1e-4
    caustic = wave(focused)
    @test caustic.nmaslov > 0
    for run in (damped, caustic)
        @test run.status === :end_of_span
        @test 1 - 1e-12 <= sum(Rational{BigInt}, run.dep[:, end]) <= 1
        @test all(>=(0), diff(run.dep; dims = 2))
    end
    @test caustic.dep[3, end] ≈ damped.dep[3, end] rtol = 1e-3
    # Helium takes most of it where the wave has its cyclotron frequency, at R = 0.672 m.
    electrons, deuterium, helium = damped.dep[:, end]
    @test helium > electrons > 1e6 * deuterium
    half = findfirst(>=(helium / 2), damped.dep[3, :])
    @test 0.65 <= damped.y[1, half] <= 0.72
    # Without a change of the description the focus stops a wave that still has power.
    stopped = wave(focused; max_maslov = 0)
    @test stopped.status === :caustic_failure && sum(stopped.dep[:, end]) < 1 / 2
    # The unlimited run transforms the same accepted endpoint into k-space.
    # The transformation leaves the ray, tube power and deposition untouched.
    crossing = findfirst(caustic.inkspace)
    @test stopped.sigma == caustic.sigma[1:crossing]
    @test stopped.y == caustic.y[:, 1:crossing]
    @test stopped.dep == caustic.dep[:, 1:crossing]
    @test stopped.lnP == caustic.lnP[1:crossing]
    @test !stopped.inkspace[end] && stopped.nmaslov == 0
    # A branch with no power stops at the same limit with a complete ledger.
    absorbed = wave(focused; max_maslov = 0, lnE20 = -Inf)
    @test absorbed.status === :absorbed && absorbed.sigma[end] > 0
    @test all(iszero, absorbed.dep) && all(==(-Inf), absorbed.lnP)
end

@testset "An absent species has no cyclotron pole" begin
    # Choose a radius at which converting the frequency to Hz and back
    # gives exactly the cyclotron frequency of the empty third channel.
    z = -0.05
    cyclotron(r) = stix_elements(CMOD, r, z).omc[3]
    r = first(x for x = 0.71:0.001:0.8 if 2π * (cyclotron(x) / (2π)) == cyclotron(x))
    freq = cyclotron(r) / (2π)
    for model in (:cld2x2, :cld3x3)
        empty = changed(; freq, model, n0 = [CMOD.n0[1:2]; 0.0])
        reduced = changed(; freq, model, (name => getfield(CMOD, name)[1:2] for name in SPECIES)...)
        a, b = map(p -> stix_elements(p, r, z), (empty, reduced))
        @test a.omc[3] == empty.omega && iszero(a.omp2[3])
        @test (a.S, a.D, a.P, a.caoc2) == (b.S, b.D, b.P, b.caoc2)
        cores = map((empty, reduced)) do p
            R._disp_core(p, r, z, -30.0, 0.0; need1st = true, need2nd = true)
        end
        c, d = cores
        @test c.U == d.U && c.dU_vec == d.dU_vec && c.dU_mat == d.dU_mat
        rates = R._damping_rates(empty, c, c.kn, c.kb, c.kp)
        @test rates == [R._damping_rates(reduced, d, d.kn, d.kb, d.kp); 0.0]
    end
end

@testset "A small optical depth survives a nonunit launch" begin
    # The integrated fraction at this span is the initial absorption
    # rate times the span to within 5e-13 relative. For these nonzero
    # offsets the change in log power is smaller than half a spacing.
    span = 1e-16
    state = [START; zeros(9)]
    rates = R._amp_rhs(CMOD, state, false, true)
    @test rates[end] < 0
    for initial in (0.0, 16.0, -32.0, -650.0, 709.0)
        wave = integrate_ray_amplitude(CMOD, START, zeros(2, 2), 0, span; lnP0 = initial)
        @test wave.status === :end_of_span
        fraction = wave.dep[:, end] ./ exp(initial)
        @test sum(fraction) ≈ -span * rates[end] rtol = 5e-13
        @test fraction ≈ span .* rates[10:12] rtol = 5e-13
        @test all(issorted, eachrow(wave.dep))
        @test wave.lnP[end] ≈ initial + span * rates[end] rtol = 5e-13
    end
end

@testset "Cold ions can absorb a wave between two widely spaced samples" begin
    # The 30 eV helium resonance fits between all stages of an otherwise
    # accepted step. Both embedded formulas missed almost the entire loss.
    problem = changed(; kphi = -1.0, t0 = [0.0, 0.0, 0.03])
    start = launch_ray(problem; LAUNCH..., s = 0.3, theta = 0.1)
    run(rtol) =
        integrate_ray_amplitude(problem, start, zeros(2, 2), 0, 0.01; rtol, atol = rtol / 10)
    fine = run(1e-12)
    @test fine.status === :end_of_span && last(fine.lnP) < -89000
    for tol in (1e-4, 1e-6, 1e-8)
        wave = run(tol)
        @test wave.status === :end_of_span && issorted(wave.lnP; rev = true)
        @test last(wave.lnP) ≈ last(fine.lnP) rtol = 2tol
        @test wave.dep[:, end] ≈ [0, 0, 1] atol = 1e-12
    end

    # At half the charge-to-mass ratio only the second harmonic
    # crosses here. This dilute population takes part of the launch.
    other = changed(; kphi = -1.0, t0 = zeros(3))
    for (field, value) in zip(SPECIES, (6.0, 2.0, 1e18, 0.7, 3.0, 0.03, 1.0, 1.0))
        push!(getproperty(other, field), value)
    end
    y = launch_ray(other; LAUNCH..., s = 0.3, theta = 0.1)
    trace(tol) =
        integrate_ray_amplitude(other, y, zeros(2, 2), 0, 0.01; rtol = tol, atol = tol / 10)
    reference_loss = trace(1e-12).dep[4, end]
    sample = trace(1e-8)
    @test sample.status === :end_of_span && issorted(sample.lnP; rev = true)
    @test 0.0378 < reference_loss < 0.038
    @test sample.dep[4, end] ≈ reference_loss atol = 1e-8
end

@testset "A grazing second harmonic can absorb a ray without a sign change" begin
    # Set ω = 2Ω₃ at (0.67, -0.13) and k∥ = 0.03 there. Choose the
    # perpendicular direction on the dispersion surface with dB/dσ = 0,
    # then integrate backward by 0.00055. Both endpoint detunings have
    # the same sign. One unrestricted step missed almost all the loss.
    p = changed(;
        acharge = [-1.0, 1.0, 1.0],
        n0 = [1e20, 9.9e19, 1e18],
        na = fill(0.9, 3),
        nb = ones(3),
        t0 = [0.0, 0.0, 0.003],
        ta = fill(0.9, 3),
        freq = 8.044655022533296e7,
        kphi = 0.4396366496055082,
    )
    y = [0.6701294738788204, -0.13538267476799803, -1.0614586148222853, 38.703852746963]
    detuning(r, z) = p.omega - 2stix_elements(p, r, z).omc[3]
    @test abs(dispersion_U(p, y)) < 1e-8
    @test abs(detuning(0.67, -0.13)) < 2eps(p.omega)
    run(step, tol) = integrate_ray_amplitude(
        p,
        y,
        zeros(2, 2),
        0,
        0.001;
        initial_step = step,
        rtol = tol,
        atol = tol / 10,
    )
    trial, fine = run(0.001, 1e-6), run(1e-10, 1e-11)
    @test trial.status === fine.status === :end_of_span
    @test detuning(y[1:2]...) * detuning(fine.y[1:2, end]...) > 0
    @test 0.99320 < fine.dep[3, end] < 0.99321
    @test trial.dep[3, end] ≈ fine.dep[3, end] atol = 1e-6
end

@testset "Transmission must cross the saddle" begin
    # In these cases the only nearby root is the incident wave itself.
    # The old search returned a factor near -1e-6 and launched a second
    # copy of the incident ray with over 87% of the remaining power.
    for model in (:cld2x2, :cld3x3)
        problem = cmod_parameters(; model, kphi = 1.0)
        args = (; LAUNCH..., s = 0.67, theta = 2.0, sigma_span = 0.018, max_conversions = 1)
        trace() = trace_rays(problem; args...)
        for policy in (R._legacy_transmission_replay, R._legacy_branch_replay)
            old = Base.ScopedValues.with(trace, policy => true)
            c = only(old.conversions).conversion
            @test c.tau^2 > 0.87
            @test (c.transmitted[3] - c.incoming[3]) / (c.saddle[3] - c.incoming[3]) < 0
            @test !policy[]
        end
        result = trace()
        @test isempty(result.conversions)
        @test only(result.rays).status === :end_of_span
        @test !R._legacy_branch_replay[]
    end
end

@testset "Transmission requires a finite eigenvalue root near a cyclotron pole" begin
    # The determinant changes sign at the helium pole beyond the saddle.
    # Its finite eigenvalue there is larger than 160 in both models.
    for model in (:cld2x2, :cld3x3)
        fraction = 0.0156
        problem = changed(;
            model,
            kphi = -3.41,
            freq = 78.2e6,
            n0 = 1e20 .* [1.0, 1 - fraction, fraction / 2],
        )
        args = (; s = 0.225, theta = 4.32, kr = -16.6, kz = 0.0)
        start = launch_ray(problem; args...)
        ray = integrate_ray(problem, start, 0, 0.025)
        @test ray.status === :conversion_event
        analyze() = analyze_conversion(problem, ray.y[:, end], ray.zdot, ray.zddot)
        old = Base.ScopedValues.with(analyze, R._legacy_transmission_replay => true)
        saddle = Base.ScopedValues.with(analyze, R._legacy_saddle_replay => true)
        @test is_valid(saddle) && saddle.transmitted == old.transmitted
        @test !R._legacy_saddle_replay[]
        @test is_valid(old) && old.tau^2 > 0.8
        @test (old.transmitted[3] - old.incoming[3]) / (old.saddle[3] - old.incoming[3]) > 1
        point = collect(old.transmitted)
        @test abs(stix_elements(problem, point[1], point[2]).omc[3] / problem.omega - 1) < 1e-10
        @test abs(dispersion_U(problem, point)) > 100
        @test !analyze().transmitted_ok
        @test !R._legacy_transmission_replay[]
    end
end

@testset "A vanishing transmission leaves the converted power intact" begin
    # The original ratio sqrt(2π exp(−πx))/(η Γ(−ix)) at x = |η|²,
    # evaluated independently with mpmath at 70 decimal digits.
    for (eta, expected) in (
        (10.0 + 12.0im, -0.7188936782128065 + 0.6951200467729742im),
        (50.0 - 3.0im, -0.2842028713577265 + 0.9587641669941694im),
    )
        @test R._conversion_beta(eta, abs2(eta), 0.0) ≈ expected atol = 1e-11
    end
    @test iszero(R._conversion_beta(0.0im, 0.0, 1.0))
    for (kphi, m) in ((9.25, 1), (10.0, 0))
        problem = cmod_parameters(; model = :cld3x3, kphi)
        wave = (; LAUNCH..., s = 0.97, theta = 3.0, m, sigma_span = 0.02, max_conversions = 1)
        result = trace_rays(problem; wave..., amplitude = true, damping = false)
        c = only(result.conversions).conversion
        @test is_valid(c) && iszero(c.tau)
        @test abs2(c.beta) ≈ 1 atol = 2eps()
        @test all(a -> a.status in (:left_domain, :end_of_span), result.amplitude)
        @test sum(a -> exp(last(a.lnP)), result.amplitude) ≈ 1 atol = 2eps()
    end
end

@testset "The rays keep the launched power, damping = $damping" for damping in (true, false)
    result = trace_rays(CMOD; LAUNCH..., sigma_span = 2.5e-2, amplitude = true, damping)
    @test length(result.amplitude) == length(result.rays) > 1
    kept = map(result.amplitude) do wave
        @test wave.status in (:end_of_span, :absorbed, :parent_absorbed)
        return isempty(wave.lnP) ? 0.0 : exp(wave.lnP[end]) + sum(wave.dep[:, end])
    end
    @test sum(kept) ≈ 1 rtol = 1e-9
    @test damping == any(wave -> any(>(0), wave.dep), result.amplitude)
end

@testset "Normalized units" begin
    units = cmod_units()
    di, rate = inertial_length(units), gyrofrequency(units)
    thermal = units.mi * alfven_speed(units)^2 / (1000 * units.e)
    eq = CMOD.eq
    problem = RayconProblem(
        units;
        r0 = eq.r0 / di,
        b0 = eq.b0 / units.B0,
        eq.iaspr,
        eq.elong,
        eq.q0,
        amass = CMOD.amass .* CMOD.cnst.mp ./ units.mi,
        n0 = CMOD.n0 ./ units.n0,
        t0 = CMOD.t0 ./ thermal,
        CMOD.acharge,
        CMOD.na,
        CMOD.nb,
        CMOD.ta,
        CMOD.tb,
        omega = CMOD.omega / rate,
        kphi = CMOD.kphi * di,
        cnst = RayconConstants(),
    )
    # The preset uses the constants of the package.
    for given in (problem, cmod_parameters(units)), name in (SPECIES..., :freq, :omega, :kphi)
        agree(getfield(given, name), getfield(CMOD, name); rtol = 1e-12)
    end
    agree((problem.eq.r0, problem.eq.b0, problem.eq.psin), (eq.r0, eq.b0, eq.psin); rtol = 1e-12)

    # The same three species expressed in deuteron units. Specifying the
    # SI constants must preserve both cyclotron frequencies and the mass
    # assigned to the annulus receiver.
    c = CMOD.cnst
    deuteron = PlasmaUnits(units.n0, units.B0, 2c.mp, c.e, units.mu0, c.c)
    length_scale = inertial_length(deuteron)
    cold = RayconProblem(
        deuteron;
        r0 = eq.r0 / length_scale,
        b0 = eq.b0 / deuteron.B0,
        eq.iaspr,
        eq.elong,
        eq.q0,
        amass = CMOD.amass ./ 2,
        n0 = CMOD.n0 ./ deuteron.n0,
        t0 = CMOD.t0 .* (1000c.e / (deuteron.mi * alfven_speed(deuteron)^2)),
        CMOD.acharge,
        CMOD.na,
        CMOD.nb,
        CMOD.ta,
        CMOD.tb,
        omega = CMOD.omega / gyrofrequency(deuteron),
        kphi = CMOD.kphi * length_scale,
        cnst = c,
    )
    @test cold.amass == CMOD.amass
    @test stix_elements(cold, 0.75, 0.0).omc ≈ stix_elements(CMOD, 0.75, 0.0).omc
    @test HybridPlasmaPIC._tah_raycon_ion_species(Float64, deuteron, cold, 2) == (1.0, 1.0)

    # Rounding the reference mass ratio first puts the helium receiver
    # one Float64 below 3 for these two reference masses.
    for mi in (1.67262192369e-27, 1.67262192595e-27)
        u = PlasmaUnits(units.n0, units.B0, mi, c.e, units.mu0, c.c)
        length_unit = inertial_length(u)
        helium = RayconProblem(
            u;
            r0 = eq.r0 / length_unit,
            eq.iaspr,
            eq.elong,
            eq.q0,
            CMOD.amass,
            CMOD.acharge,
            n0 = CMOD.n0 ./ u.n0,
            CMOD.na,
            CMOD.nb,
            t0 = CMOD.t0 ./ thermal,
            CMOD.ta,
            CMOD.tb,
            omega = CMOD.omega / gyrofrequency(u),
            kphi = CMOD.kphi * length_unit,
            cnst = c,
        )
        @test helium.amass[3] == Float64(3big(mi) / big(c.mp))
        @test HybridPlasmaPIC._tah_raycon_ion_species(Float64, u, helium, 3) == (2.0, 3.0)
    end

    # A place in units of di and a wave number in units of 1/di.
    scale = [1 / di, 1 / di, di, di]
    launch = (; LAUNCH..., kr = LAUNCH.kr * di)
    start = launch_ray(units, CMOD; launch...)
    @test start ≈ START .* scale rtol = 1e-12
    front = [50.0 5.0; 5.0 30.0]
    antenna = antenna_focusing(CMOD, START) .* di^2
    @test antenna_focusing(units, CMOD, start) ≈ antenna rtol = 1e-10
    function same_wave(a, b, rtol)
        @test a.status === b.status && a.inkspace == b.inkspace
        isempty(a.sigma) && return nothing
        @test a.y ≈ b.y .* scale rtol = 1e-9
        @test a.W ≈ b.W .* map(k -> k ? di^-2 : di^2, b.inkspace)' rtol = rtol
        @test a.lnE2 ≈ b.lnE2 rtol = rtol
        @test a.dep ≈ b.dep rtol = rtol
        return nothing
    end
    span = (0, 2e-3)
    a, b = integrate_ray(units, CMOD, start, span...), integrate_ray(CMOD, START, span...)
    @test a.status === b.status
    @test a.y ≈ b.y .* scale rtol = 1e-9
    # Use identical represented SI input so both divided differences are
    # taken on exactly the same accepted steps, including the event bracket.
    si = [start[1] * di, start[2] * di, start[3] / di, start[4] / di]
    event = integrate_ray(units, CMOD, start, 0, 2e-2)
    physical = integrate_ray(CMOD, si, 0, 2e-2)
    @test event.status === physical.status === :conversion_event
    @test event.sigma == physical.sigma
    @test event.zdot ≈ physical.zdot .* scale rtol = 2eps()
    @test event.zddot ≈ physical.zddot .* scale rtol = 2eps()
    plain = integrate_ray(units, CMOD, start, span...; detect_conversion = false)
    @test isempty(plain.zdot) && isempty(plain.zddot)
    # This front has norm close to 4000 m⁻² and inverse norm close to
    # 1/8 m² over two tiny steps. The two thresholds scale oppositely.
    focus = [4000.0 0.0; 0.0 8.0] .* di^2
    function switches(; limits...)
        wave = integrate_ray_amplitude(
            units,
            CMOD,
            start,
            focus,
            0,
            6e-10;
            initial_step = 1e-10,
            damping = false,
            limits...,
        )
        @test wave.status === :end_of_span
        return wave.inkspace
    end
    @test switches(; wmax_x = 1e4di^2, max_maslov = 0) == [false, false, false]
    @test switches(; wmax_k = 0.01 / di^2) == [false, true, false]
    @test switches(; wmax_x = 3000di^2, wmax_k = 0.25 / di^2) == [false, true, true]
    same_wave(
        integrate_ray_amplitude(units, CMOD, start, front .* di^2, span...; damping = false),
        integrate_ray_amplitude(CMOD, START, front, span...; damping = false),
        1e-9,
    )
    options = (sigma_span = 2e-2, amplitude = true)
    a = trace_rays(units, CMOD; launch..., W0 = front .* di^2, options...)
    b = trace_rays(CMOD; LAUNCH..., W0 = front, options...)
    @test map(ray -> ray.parent, a.rays) == map(ray -> ray.parent, b.rays)
    for (p, q) in zip(a.rays, b.rays)
        @test p.y ≈ q.y .* scale rtol = 1e-9
    end
    foreach((p, q) -> same_wave(p, q, 1e-6), a.amplitude, b.amplitude)
    for (p, q) in zip(a.conversions, b.conversions)
        p, q = p.conversion, q.conversion
        agree((p.tau, p.eta2, p.beta), (q.tau, q.eta2, q.beta); rtol = 1e-9)
        for name in (:saddle, :incoming, :converted, :transmitted)
            @test collect(getfield(p, name)) ≈ collect(getfield(q, name)) .* scale rtol = 1e-9
        end
    end
end

@testset "Refused inputs" begin
    eq, y, plane = CMOD.eq, [0.75, 0.0, -20.0, 0.0], zeros(2, 2)
    fast = cmod_parameters(; model = :msw1x1)
    ray(; y = START, from = 0, to = 1e-3, options...) =
        () -> integrate_ray(CMOD, y, from, to; options...)
    wave(; y = START, W = plane, to = 1e-3, options...) =
        () -> integrate_ray_amplitude(CMOD, y, W, 0, to; options...)
    convert_at(y, velocity, bend; problem = CMOD) =
        () -> analyze_conversion(problem, y, velocity, bend)
    flat = (START[1], 0.0, -31.5, 0.0)
    none = (; (name => Float64[] for name in SPECIES)...)
    check_inputs(
        "q0 must be finite and positive" =>
            () -> SolovevEquilibrium(; b0 = 1, r0 = 1, q0 = 0, iaspr = 0.3, elong = 1),
        "at least one species" => () -> changed(; none...),
        "acharge must have one entry per species" => () -> changed(; acharge = [-1.0]),
        "t0 must be finite" => () -> changed(; t0 = [1, 2, NaN]),
        "t0 must be non-negative" => () -> changed(; t0 = [1, -1, 0]),
        "amass must be positive" => () -> changed(; amass = [1, 2, 0]),
        "n0 must be non-negative" => () -> changed(; n0 = [1, 2, -1]),
        "exponents nb must be positive" => () -> changed(; nb = zeros(3)),
        "freq must be finite and positive" => () -> changed(; freq = 0),
        "kphi must be finite" => () -> changed(; kphi = Inf),
        "model must be :cld2x2" => () -> changed(; model = :other),
        "must remain finite in Float64" => () -> changed(; n0 = [1, 2, big(10.0)^400]),
        "must stay positive in Float64" => () -> changed(; nb = [1, 2, big(10.0)^-400]),
        "must fit the Float64 rate domain" => () -> changed(; freq = 1e308),
        "rho must be finite and ≥ 0" => () -> solovev_flux(eq, -0.1, 0),
        "theta must be finite" => () -> solovev_flux(eq, 0.1, NaN),
        "order must be 0, 1, 2 or 3" => () -> solovev_flux(eq, 0.1, 0; order = 4),
        "derivatives require sflxa = 0" => () -> solovev_flux(eq, 0.1, 0; order = 1, sflxa = 1),
        "singular on the magnetic axis" => () -> solovev_flux(eq, 0, 0; order = 1),
        "s must be finite and positive" => () -> map_flux(eq, 0, 0),
        "theta must be finite" => () -> map_flux(eq, 0.5, Inf),
        "ns ≥ 2 and nt ≥ 4" => () -> flux_surface_mesh(eq; ns = 1),
        "rho must be finite and positive" => () -> magnetic_geometry(eq, 0, 0),
        "theta must be finite" => () -> magnetic_geometry(eq, 0.1, NaN),
        "outside the plasma" => () -> plasma_profiles(CMOD, 1),
        "outside the temperature profile" => () -> plasma_profiles(changed(; ta = [2, 2, 2]), 0.8),
        "not bracketed" => () -> R._brent(x -> x + 1, 0.0, 1.0),
        "not finite at the starting guess" => () -> R._fzero_near(x -> NaN, 1.0),
        "left the function domain" => () -> R._fzero_near(x -> x == 1 ? 1.0 : NaN, 1.0),
        "could not bracket a root" => () -> R._fzero_near(x -> 1.0, 1.0),
        "state must be (r, z, kr, kz)" => () -> dispersion_U(CMOD, y[1:3]),
        "state must be finite" => () -> dispersion_U(CMOD, y .* NaN),
        "4 or 20 components" => () -> trajectory_rhs(CMOD, y[1:3]),
        "supports :cld2x2 and :cld3x3" => () -> trajectory_rhs(fast, y),
        "no radial wavenumber" => () -> launch_ray(CMOD; LAUNCH..., m = 100),
        "must be 4-vectors" => convert_at(y, y, y[1:3]),
        "conversion inputs must be finite" => convert_at(y, y, y .* NaN),
        "conversion inputs must be finite" => convert_at(y, y, y .* big(10.0)^400),
        "degenerate osculating plane" => convert_at(y, y, y),
        "analysis requires :cld2x2" => convert_at(y, [1, 0, 0, 0], [0, 0, 1, 0]; problem = fast),
        "state must be (r, z, kr, kz)" => ray(; y = y[1:3]),
        "state must be finite" => ray(; y = y .* NaN),
        "sigma_end must exceed sigma0" => ray(; to = 0),
        "rtol and atol must be positive" => ray(; rtol = 0),
        "initial_step must be positive" => ray(; initial_step = 0),
        "state must be (r, z, kr, kz)" => wave(; y = y[1:3]),
        "symmetric 2×2 focusing tensor" => wave(; W = [1.0 2.0; 3.0 4.0]),
        "initial state must be finite" => wave(; y = START .* NaN),
        "sigma_end must exceed sigma0" => wave(; to = 0),
        "rtol and atol must be positive" => wave(; atol = 0),
        "caustic thresholds must be positive" => wave(; wmax_x = 0),
        "initial_step must be positive" => wave(; initial_step = 0),
        "amplitude state must be finite" => wave(; lnE20 = Inf),
        "state must be (r, z, kr, kz)" => () -> antenna_focusing(CMOD, y[1:3]),
        "state must be (r, z, kr, kz)" => () -> antenna_focusing(cmod_units(), CMOD, [y; 0]),
        "ill-defined here" => () -> antenna_focusing(CMOD, collect(flat)),
        "sigma_span must be positive" => () -> trace_rays(CMOD; LAUNCH..., sigma_span = 0),
        "max_conversions must be ≥ 0" => () -> trace_rays(CMOD; LAUNCH..., max_conversions = -1),
        "omega must be finite and positive" =>
            () -> RayconProblem(
                cmod_units();
                (name => getfield(CMOD, name) for name in SPECIES)...,
                r0 = 1,
                iaspr = 0.3,
                elong = 1,
                q0 = 1,
                omega = 0,
                kphi = 1,
            ),
    )
end
