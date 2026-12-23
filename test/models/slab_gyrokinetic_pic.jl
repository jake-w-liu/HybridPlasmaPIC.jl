# Collisionless full-f gyrocentres in a periodic slab, against a direct evaluation of the
# equations in docs/SLAB_GYROKINETIC.md.
using HybridPlasmaPIC, LinearAlgebra, Test, Main.TestSupport
const H = HybridPlasmaPIC
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

const N, L, POINTS, B0 = (3, 4, 3), (3.0, 5.0, 4.0), 4, 1.25
const D, CELL, NODES = L ./ N, prod(L) / prod(N), vec(CartesianIndices(N))

# Two populations of three markers. One is a tracer, one lies outside of the box, and one lies
# below it by the smallest number. The charge of the second population decides whether they are
# neutral. The units of charge and number change all inputs, but not the motion.
function build(charge; charge_unit = 1.0, number_unit = 1.0, e = 1.0, options...)
    first_set = GyrocentreSet{Float64}(3; q = 2charge_unit, m = 6)
    second_set = GyrocentreSet{Float64}(3; q = charge * charge_unit, m = 0.5)
    X = [3.3 2.2 1.4 0.9 2.7 1.8; 1.1 4.4 2.9 0.2 3.3 1.7; 3.7 0.6 1.9 2.6 0 3.2]
    X[3, 5] = -nextfloat(0.0)
    foreach(d -> (first_set.X[d] .= X[d, 1:3]; second_set.X[d] .= X[d, 4:6]), 1:3)
    first_set.vpar .= (0.5, -1, 0.25)
    second_set.vpar .= (1, -0.75, 0.5)
    first_set.mu .= (0.25, 0, 0.5) .* charge_unit
    second_set.mu .= (0.125, 0.5, 0.25) .* charge_unit
    first_set.weight .= (1, 0.5, 2) .* number_unit
    second_set.weight .= (4, 3, 0) .* number_unit
    species = [first_set, second_set]
    units = (; B0 = B0 / charge_unit, e = e * charge_unit, nring = POINTS, field_rtol = 1e-12)
    return SlabGyrokineticPIC(FourierGrid(N, L), species; units..., options...), species
end
model(charge; options...) = (run = build(charge; options...); init!(run...); run)

# The reference solves for the fields with dense matrices and takes every derivative along a
# complex step, so it repeats no solver and no derivative formula of the package.
struct Reference
    options::Dict{Symbol,Any}
    markers::Vector{NTuple{4,Float64}} # Charge, mass, magnetic moment and weight.
    polarization::Matrix{Float64}
    response::Matrix{Float64}          # Of the adiabatic electrons or of the vacuum.
    magnetic::Matrix{Float64}          # Empty without a vector potential.
end

strength(a) = sqrt(sum(a .^ 2))
cross(a, b) = [a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1]]
gradient(f, X) = [imag(f(X + 1e-30im * (1:3 .== d))) / 1e-30 for d = 1:3]

# Direction (u, v, 1) of the guide field.
function tilt(options, X)
    option(name, default) = get(options, name, default)
    modes, turns = option(:mirror_modes, (1, 1)), option(:mirror_phase_turns, (0, 0))
    u = option(:mirror_amplitude, 0) * sin(2pi * (modes[1] * X[3] / L[3] + turns[1]))
    v = option(:mirror_y_amplitude, 0) * cos(2pi * (modes[2] * X[3] / L[3] + turns[2]))
    shear = option(:mirror_x_shear, (mode = 0, phase_turns = 1 / 4))
    v *= sin(2pi * (shear.mode * X[1] / L[1] + shear.phase_turns))
    return ComplexF64[u, v, 1]
end

# The three nodes next to a coordinate with the weights of the triangular cloud.
function cloud(x, d)
    node = round(Int, real(x) / D[d])
    s = x / D[d] - node
    weights = ((1 - 2s)^2 / 8, 3 / 4 - s^2, (1 + 2s)^2 / 8)
    return ntuple(i -> (mod1(node + i - 1, N[d]), weights[i]), 3)
end

# Share of every node in a marker: the mean cloud weight over the points of its Larmor ring.
function shares(ref, X, (q, m, mu, _))
    w = tilt(ref.options, X)
    first_axis = [1, 0, -w[1]] / sqrt(1 + w[1]^2)
    second_axis = cross(w / strength(w), first_axis)
    radius = sqrt(2m * mu / (B0 * strength(w))) / abs(q)
    get(ref.options, :electromagnetic_gyroaverage, nothing) === :zero_larmor && (radius = 0)
    out = zeros(ComplexF64, N)
    for k = 0:(POINTS-1)
        turn = cospi(2k / POINTS) * first_axis + sinpi(2k / POINTS) * second_axis
        x, y, z = X + radius * turn
        for (i, a) in cloud(x, 1), (j, b) in cloud(y, 2), (l, c) in cloud(z, 3)
            out[i, j, l] += a * b * c / POINTS
        end
    end
    return vec(out)
end

# Quadratic form of the forward and backward differences with a tensor for each node.
function stiffness(tensors)
    total = zeros(prod(N), prod(N))
    for (tensor, node) in zip(tensors, NODES), shift in (-1, 1)
        G = zeros(3, prod(N))
        for d = 1:3
            next = ntuple(i -> mod1(node[i] + shift * (i == d), N[i]), 3)
            G[d, LinearIndices(N)[next...]] += shift / D[d]
            G[d, LinearIndices(N)[node]] -= shift / D[d]
        end
        total += G' * tensor * G / 2
    end
    return total
end

# Matrix with one eigenvalue for each Fourier mode, and the size of the wavenumbers.
function spectral(values)
    F = [cispi(2sum((Tuple(I) .- 1) .* (Tuple(J) .- 1) ./ N)) for I in NODES, J in NODES]
    return real(F * Diagonal(values) * F') / prod(N)
end
const WAVES = [2pi .* min.(Tuple(I) .- 1, N .+ 1 .- Tuple(I)) ./ L for I in NODES]
# Mean over the nodes with the same index along one axis.
average(d) = [I[d] == J[d] for I in NODES, J in NODES] * N[d] / prod(N)

function Reference(species, options)
    markers = [(p.q, p.m, p.mu[i], p.weight[i]) for p in species for i = 1:nparticles(p)]
    mass, charge = sum(s[2] * s[4] for s in markers), sum(s[1] * s[4] for s in markers)
    susceptibility = mass / (prod(L) * B0^2)
    permittivity = get(options, :permittivity, 0)
    magnetic = get(options, :permeability, nothing)
    unit = Matrix(1.0I, 3, 3)
    policy = get(options, :polarization, magnetic === nothing ? :reference : :local_perpendicular)
    if policy === :local_perpendicular
        # The energy density is susceptibility*|b x grad(phi)|^2/2 with B0^2/B^2.
        guides = [real(tilt(options, complex([((Tuple(I) .- 1) .* D)...]))) for I in NODES]
        tensors = [(sum(w .^ 2) * unit - w * w') / sum(w .^ 2)^2 for w in guides]
        polarization = susceptibility * stiffness(tensors)
        response = permittivity * stiffness(fill(unit, prod(N)))
    else
        across = [k[1]^2 + k[2]^2 for k in WAVES]
        symbol = susceptibility * across
        if policy === :maxwellian_flr
            # 1 - I0(b)*exp(-b) is the mean of 1 - exp(-b*(1 - cos(t))) over all angles t.
            loss(b) = sum(j -> -expm1(-b * (1 - cospi(j / 32))), 0:63) / 64
            symbol = zero(across)
            for (p, T) in zip(species, options[:polarization_temperatures])
                squared_radius = p.m * T / (p.q * B0)^2
                symbol += p.q^2 * sum(p.weight) / (prod(L) * T) * loss.(squared_radius * across)
            end
        end
        polarization = spectral(symbol)
        response = permittivity * spectral([sum(k .^ 2) for k in WAVES])
    end
    # The adiabatic electrons respond to the potential minus its mean over y and z.
    iszero(permittivity) &&
        (response = options[:e] * charge / (prod(L) * options[:Te]) * (I - average(1)))
    current = zeros(0, 0)
    if magnetic !== nothing
        current = stiffness(fill(Matrix(Diagonal([1.0, 1, 0])), prod(N))) / magnetic
    end
    return Reference(options, markers, polarization, response, current)
end

# Columns with the position and the parallel velocity of each marker.
state(species) = Matrix(vcat([hcat(p.X..., p.vpar) for p in species]...)')
columns(ref) = [getindex.(ref.markers, i) for i = 1:4]

# Charge density, potential, parallel vector potential and its share in the canonical velocity.
function fields(ref, Z; mechanical = false)
    q, m, _, w = columns(ref)
    rows = [real(shares(ref, complex(Z[1:3, p]), s)) for (p, s) in enumerate(ref.markers)]
    G = reduce(hcat, rows)
    rho = G * (q .* w) / CELL
    phi = (ref.polarization + ref.response .+ 1 / prod(N)) \ (rho .- sum(rho) / prod(N))
    isempty(ref.magnetic) && return (; rho, phi, a = zero(phi), shift = zero(q), G)
    # The current has no mean over a plane of constant z.
    P = G - average(3) * G
    skin = mechanical ? zero(average(3)) : P * Diagonal(w .* q .^ 2 ./ m) * P' / CELL
    a = (ref.magnetic + skin + average(3)) \ (P * (w .* q .* Z[4, :]) / CELL)
    return (; rho, phi, a, shift = q ./ m .* (P' * a), G)
end

# The guide field and the effective field B* = B + (m*v/q)*curl(b) at a marker.
function guide(ref, X, v, (q, m, _, _))
    unit(Y) = (w = tilt(ref.options, Y); w / strength(w))
    B = B0 * real(tilt(ref.options, X))
    dx, dy, dz = eachrow(reduce(hcat, [gradient(Y -> unit(Y)[c], X) for c = 1:3]))
    return B, B + m * v / q * [dy[3] - dz[2], dz[1] - dx[3], dx[2] - dy[1]]
end

function rates(ref, Z)
    (; phi, a, shift) = fields(ref, Z)
    out = similar(Z)
    for (p, s) in enumerate(ref.markers)
        q, m, mu, _ = s
        X, v = complex(Z[1:3, p]), Z[4, p] - shift[p]
        B, effective = guide(ref, X, v, s)
        b = B / strength(B)
        potential(Y) = q * sum(shares(ref, Y, s) .* (phi - v * a))
        energy(Y) = potential(Y) + mu * B0 * strength(tilt(ref.options, Y))
        slope = gradient(energy, X)
        out[1:3, p] = (v * effective + cross(b, slope) / q) / sum(b .* effective)
        out[4, p] = -sum(effective .* slope) / (m * sum(b .* effective))
    end
    return out
end

function advance(ref, Z, h)
    k1 = rates(ref, Z)
    k2 = rates(ref, Z + h / 2 * k1)
    k3 = rates(ref, Z + h / 2 * k2)
    k4 = rates(ref, Z + h * k3)
    return Z + h / 6 * (k1 + 2k2 + 2k3 + k4)
end

# Compare the model with the reference state and return the energy.
function check_state(ref, Z, st, species; deposit = 1e-12)
    # The field of a uniform polarization has a direct solution. The other solvers stop at a
    # residual of 1e-12.
    tolerance = st.polarization === nothing ? 1e-13 : 1e-10
    q, m, mu, w = columns(ref)
    (; rho, phi, a, shift, G) = fields(ref, Z)
    v, found = Z[4, :] - shift, state(species)
    @test maximum(abs, rem.(found[1:3, :] - Z[1:3, :], [L...], RoundNearest)) <= tolerance
    @test all(0 .<= found[1:3, :] .< [L...])
    @test found[4, :] ≈ v atol = tolerance
    @test maximum(abs, vec(st.rho_gc) - rho) <= deposit * maximum(abs, rho)
    @test vec(st.phi) ≈ phi atol = tolerance

    d = slab_gyrokinetic_diagnostics(st, species)
    sites = [guide(ref, complex(Z[1:3, p]), v[p], s) for (p, s) in enumerate(ref.markers)]
    sizes = strength.(first.(sites))
    quadratic(matrix, x) = CELL * sum(x .* (matrix * x)) / 2
    kinetic = !haskey(ref.options, :Te)
    electrons = quadratic(ref.response, phi)
    energies = [
        d.energy.parallel => sum(w .* m .* v .^ 2) / 2,
        d.energy.magnetic_moment => sum(w .* mu .* sizes),
        d.energy.polarization => quadratic(ref.polarization, phi),
        d.energy.electron_response_free_energy => kinetic ? 0 : electrons,
    ]
    kinetic && push!(energies, d.energy.vacuum_electric => electrons)
    isempty(ref.magnetic) || push!(energies, d.energy.magnetic => quadratic(ref.magnetic, a))
    for (value, expected) in energies
        @test value ≈ expected atol = 1e-10
    end
    total = sum(last, energies)
    @test d.energy.total ≈ total atol = 1e-10
    @test abs(d.energy.field_pairing_defect) <= 1e-10
    @test d.parallel_momentum ≈ sum(w .* m .* v) atol = 1e-10

    # The largest wavenumber across the field belongs to a corner of the Fourier box.
    radii = sqrt.(2m .* mu ./ sizes) ./ abs.(q)
    corner = [maximum(k -> k[i], WAVES) for i = 1:3]
    reach(b) = maximum(strength(cross(corner .* (s, t, 1), b)) for s in (-1, 1), t in (-1, 1))
    @test d.max_radius ≈ maximum(radii)
    @test d.max_resolved_kperp_radius ≈ maximum(radii .* reach.(first.(sites) ./ sizes))
    if haskey(d, :minimum_parallel_Bstar)
        @test d.minimum_parallel_Bstar ≈ minimum(sum(B .* S) / strength(B) for (B, S) in sites)
    end

    charge, report = sum(q .* w), d.last_field
    @test report === st.last_report && d.range_resolved
    @test report.residual <= report.tolerance && report.gauge <= report.gauge_tolerance
    @test report.ion_dc_mean ≈ charge / prod(L) atol = 1e-14
    deviation = maximum(abs, phi - average(1) * phi)
    amplitude = kinetic ? 0 : ref.options[:e] / ref.options[:Te] * deviation
    @test report.electron_response_amplitude ≈ amplitude atol = 1e-10
    if !isempty(ref.magnetic)
        excluded = maximum(abs, average(3) * G * (w .* q .* v)) / CELL
        @test d.last_ampere.excluded_current ≈ excluded atol = 1e-10
        @test d.last_ampere.residual <= d.last_ampere.tolerance
    end
    return total
end

const ADIABATIC, KINETIC = (; Te = 2.0, e = 0.5), (; permittivity = 0.25)
const PLANAR = (; mirror_amplitude = 0.3)
const VECTOR = (; mirror_amplitude = 0.3, mirror_y_amplitude = 0.4)
const HARMONICS = (; mirror_modes = (2, 1), mirror_phase_turns = (0.125, 0.25))
const LOCAL = (; polarization = :local_perpendicular)
const FLR = (; polarization = :maxwellian_flr, polarization_temperatures = (0.5, 2.0))
const SHEAR = (; mirror_x_shear = (mode = 1, phase_turns = 0.125))
const MAGNETIC = (; permeability = 0.5)
const DRIFT = (; electromagnetic_gyroaverage = :zero_larmor)

# The number is the format of the checkpoint. The last entry holds diagnostics of the option.
const CASES = [
    ("adiabatic electrons", 1, 1.0, (; ADIABATIC...), (;)),
    ("a planar guide", 3, 1.0, (; ADIABATIC..., PLANAR...), (; PLANAR...)),
    ("a planar harmonic", 20, 1.0, (; ADIABATIC..., PLANAR..., HARMONICS...), PLANAR),
    ("local polarization", 4, 1.0, (; ADIABATIC..., LOCAL...), (;)),
    ("a negative population", 22, -0.5, (; ADIABATIC..., PLANAR..., LOCAL...), (;)),
    ("Maxwellian polarization", 21, -1.0, (; KINETIC..., FLR...), (;)),
    ("kinetic electrons", 6, -1.0, (; KINETIC...), (;)),
    ("a vector guide", 7, 1.0, (; ADIABATIC..., VECTOR..., LOCAL...), (; VECTOR...)),
    ("vector harmonics", 20, -1.0, (; KINETIC..., VECTOR..., HARMONICS...), HARMONICS),
    ("a sheared guide", 26, -1.0, (; KINETIC..., VECTOR..., LOCAL..., SHEAR...), SHEAR),
    ("a vector potential", 8, -1.0, (; KINETIC..., MAGNETIC...), (;)),
    ("no Larmor radius", 15, -1.0, (; KINETIC..., MAGNETIC..., DRIFT...), DRIFT),
]

@testset "One step solves the equations with $(first(case))" for case in CASES
    _, format, charge, options, shown = case
    st, species = model(charge; options...)
    @test H._sg_checkpoint_schema(st) == format
    policy(x) = get(x, :electromagnetic_gyroaverage, nothing)
    @test policy(H._sg_configuration(st)) == policy(options)
    ref = Reference(species, Dict{Symbol,Any}(pairs(options)))
    Z = state(species)
    Z[4, :] += fields(ref, Z; mechanical = true).shift
    before = check_state(ref, Z, st, species; deposit = 96eps())
    @test step!(st, species, 0.25) === st
    after = check_state(ref, advance(ref, Z, 0.25), st, species)
    d = slab_gyrokinetic_diagnostics(st, species)
    @test (d.time, d.step, d.last_dt) == (0.25, 1, 0.25)
    @test (d.number, d.charge) == ([3.5, 7], [7, 7charge])
    @test d.electron_background_charge == -7 - 7charge
    isempty(ref.magnetic) || @test d.energy.last_total_change ≈ after - before atol = 1e-10
    @test all(key -> isequal(d[key], shown[key]), keys(shown))

    # The mean of any potential over a ring and the slopes of this mean.
    potential = sin.(1:prod(N))
    copyto!(st.work.phi, potential)
    for (p, s) in enumerate(ref.markers)
        average(X) = sum(shares(ref, X, s) .* potential)
        X = complex(state(species)[1:3, p])
        ring = H._sg_ring(st, species, fldmod1(p, 3)..., st._radius)
        expected = [real(average(X)); gradient(average, X)]
        @test collect(H._sg_gather(st, ring)) ≈ expected atol = 1e-13
    end
end

@testset "Extreme units of charge and number do not change the motion" begin
    st, species = model(1.0; ADIABATIC...)
    step!(st, species, 0.25)
    # Tiny marker numbers need the exact charge sum, tiny potentials the exact gradient, and
    # huge densities a scaled transform.
    units = ((1.0, 2.0^-1015), (2.0^1015, 2.0^-1015), (1.0, 2.0^1018))
    for (charge_unit, number_unit) in units
        scaled, twins = model(1.0; charge_unit, number_unit, ADIABATIC...)
        step!(scaled, twins, 0.25)
        @test state(twins) ≈ state(species) atol = 1e-10
        density, report = 14 * charge_unit * number_unit / prod(L), scaled.last_report
        @test report.ion_dc_mean ≈ density rtol = 64eps()
        @test abs(report.ion_dc_inventory_defect) <= 64eps() * density
    end
end

@testset "The samples of a ring are added without any rounding" begin
    Q = H._exact_rational
    empty_sum = ((0.0, 0.0, true), nothing)
    # The sum of the first three numbers needs more digits than two numbers can hold.
    for samples in ((1.0, 2.0^-60, 2.0^-120, -1.0), (0.5, 1 // big(3), 2.0^-60, -0.5), (0.1, 0.2))
        total = foldl(H._sg_stream_add, samples; init = empty_sum)
        mean = H._gyro_ring_mean(total..., length(samples), Float64)
        @test mean == Float64(sum(Q, samples) / length(samples))
    end
end

@testset "The polarization of a Maxwellian is accurate for all Larmor radii" begin
    # 1 - I0(b)*exp(-b) is the mean of 1 - exp(-b*(1 - cos(t))) over all angles t. The mean
    # over equal steps converges faster than any power of the number of steps.
    for b in (1e-18, 1e-9, 0.5, 1.0, 20.0, 128.0, 129.0, 1e4)
        mean = sum(j -> -expm1(-2b * sinpi(j / 1024)^2), 0:1023) / 1024
        @test Float64(H._sg_maxwellian_complement(H._exact_rational(b))) ≈ mean rtol = 1e-14
    end
    @test H._sg_maxwellian_complement(H._exact_rational(0x1p112)) == 1
end
