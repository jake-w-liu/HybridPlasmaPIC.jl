module ToroidalAnnulusHybridTests
using Test
using Random
using LinearAlgebra
using HybridPlasmaPIC
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

function fixture(::Type{T}; pressure_reservoir = (T(1 / 4), T(1 / 32)), options...) where {T}
    mesh = ToroidalAnnulusGrid((3, 3, 3); R0 = 2, r_inner = 1 / 4, r_outer = 1 / 2, T = T)
    count = (mesh.n[1] - 1) * mesh.n[2] * mesh.n[3]
    species = [
        ParticleSet{3,T}(count; q = 1, m = 1),
        ParticleSet{3,T}(count; q = 2, m = 3),
        ParticleSet{3,T}(0; q = 3, m = 5),
    ]
    for (index, p) in enumerate(species[1:2])
        load_toroidal_annulus_cold!(
            p,
            mesh;
            number_density = T(index == 1 ? 3 / 4 : 1 / 4),
            velocity = (T(1 / 64), -T(1 / 128), T(1 / 32)),
        )
        p.id .= UInt64.(index * count .+ (1:count))
        p.tag .= UInt32(index)
    end
    beta = toroidal_annulus_vacuum_flux(mesh; strength = T(1 / 2))
    pressure = zeros(T, mesh.n)
    for I in CartesianIndices(pressure)
        u, v = mesh.op.coordinates[2][I[2]], mesh.op.coordinates[3][I[3]]
        # Sole beta3 stays phi-independent so its initial logical divergence is zero.
        beta[3][I] *= one(T) + cospi(T(2) * u) / T(16)
        pressure[I] = T(1 / 8) * (one(T) + sinpi(T(2) * u) / T(8) + cospi(T(2) * v) / T(8))
    end
    st = ToroidalAnnulusHybridPIC(
        mesh,
        species;
        beta0 = beta,
        pe0 = pressure,
        pressure_reservoir,
        options...,
    )
    return mesh, st, species
end

function annulus_equilibrium_fixture(::Type{T}; reservoirs = (T(1) / 10, T(1) / 10)) where {T}
    mesh = ToroidalAnnulusGrid((5, 5, 5); R0 = T(2), r_inner = T(1) / 2, r_outer = T(1), T)
    count = (mesh.n[1] - 1) * mesh.n[2] * mesh.n[3]
    p = ParticleSet{3,T}(count; q = one(T), m = one(T))
    load_toroidal_annulus_cold!(
        p,
        mesh;
        number_density = one(T),
        velocity = (zero(T), zero(T), zero(T)),
    )
    p.id .= UInt64.(1:count)
    fill!(p.tag, UInt32(0))
    beta = toroidal_annulus_vacuum_flux(mesh; strength = one(T))
    pressure = fill(T(1) / 10, mesh.n)
    st = ToroidalAnnulusHybridPIC(
        mesh,
        [p];
        beta0 = beta,
        pe0 = pressure,
        pressure_reservoir = reservoirs,
    )
    return mesh, st, p
end

# Independent eight-corner CIC sum, with the declared stored coordinate/weight
# contract. Only final IEEE rational rounding uses the shared scalar converter.
function density_reference(mesh, species, ::Type{T}) where {T}
    charge = fill(zero(Q), mesh.n)
    for p in species, marker in eachindex(p.weight)
        s = ntuple(d -> (d == 1 ? p.x[d][marker] : mod(p.x[d][marker], one(T))) / mesh.dx[d], 3)
        base = map(x -> floor(Int, x), s)
        fraction = ntuple(d -> s[d] - base[d], 3)
        for corner in CartesianIndices((2, 2, 2))
            weight = Q(p.q) * Q(p.weight[marker])
            for d = 1:3
                weight *= Q(corner[d] == 1 ? one(T) - fraction[d] : fraction[d])
            end
            index = ntuple(
                d ->
                    d == 1 ? clamp(base[d] + corner[d], 1, mesh.n[d]) :
                    mod(base[d] + corner[d] - 1, mesh.n[d]) + 1,
                3,
            )
            charge[index...] += weight
        end
    end
    density = similar(charge, T)
    for I in CartesianIndices(charge)
        volume =
            Q(mesh.tau)^2 *
            Q(mesh.r[I[1]]) *
            Q(mesh.R[I[1], I[2]]) *
            Q(mesh.op.sbp.H[I[1]]) *
            Q(mesh.dx[2]) *
            Q(mesh.dx[3])
        density[I] = H._from_exact(T, charge[I] / volume)
    end
    return density
end

function leaves(st, species)
    particles = Tuple(a for p in species for a in (p.x..., p.v..., p.weight, p.id, p.tag))
    return (st.beta..., H._tah_field_arrays(st.fields)..., particles...)
end

function make_stale!(st, species)
    foreach(a -> fill!(a, NaN), (st.beta..., H._tah_field_arrays(st.fields)...))
    for p in species
        foreach(a -> fill!(a, NaN), (p.x..., p.v..., p.weight))
        p.q, p.m = NaN, NaN
    end
    st.initialized, st.time, st.step, st.last_dt = false, NaN, -3, NaN
    return nothing
end

@testset "Coupled toroidal annulus essentials" begin
    T = Float64
    mesh, st, species = fixture(T)
    broad = ToroidalAnnulusHybridPIC(
        mesh,
        Any[species...];
        closure = st.closure,
        beta0 = map(copy, st.beta),
        pe0 = copy(st.fields.pe),
        pressure_reservoir = st.pressure_reservoir,
    )
    @test all(broad.owners[i] === species[i] for i in eachindex(species))
    # Retain the previous column-major face snapshot as an independent
    # representation reference, including stored signed zero values.
    old_normal = ntuple(2) do side
        Tuple(vec(copy(view(st.beta[1], side == 1 ? 1 : mesh.n[1], :, :))))
    end
    @test isequal(broad._normal_flux, old_normal)
    point = (T(1 / 8), zero(T), zero(T))
    @test to_cartesian(mesh, point) == (T(19 / 8), zero(T), zero(T))
    @test to_logical(mesh, to_cartesian(mesh, point)) == point
    @test_throws ArgumentError ToroidalAnnulusGrid(
        (3, 4, 3);
        R0 = 2,
        r_inner = 1 / 4,
        r_outer = 1 / 2,
        T = T,
    )
    seed = toroidal_annulus_vacuum_flux(mesh; strength = T(1 / 2))
    @test all(iszero, seed[1]) && all(iszero, seed[2])
    @test all(
        I ->
            seed[3][I] ==
            H._from_exact(T, Q(mesh.tau) * Q(mesh.r[I[1]]) / (2Q(mesh.R[I[1], I[2]]))),
        CartesianIndices(mesh.n),
    )
    # The first quiet marker is at the midpoint of the first actual cell.
    p = first(species)
    coordinates = mesh.op.coordinates
    marker = ntuple(d -> H._from_exact(T, (Q(coordinates[d][1]) + Q(coordinates[d][2])) / 2), 3)
    @test ntuple(d -> p.x[d][1], 3) == marker
    r = H._from_exact(T, Q(mesh.r_inner) + Q(marker[1]))
    major = H._from_exact(T, Q(mesh.R0) + Q(r) * Q(cospi(T(2) * marker[2])))
    cell = prod(Q(coordinates[d][2]) - Q(coordinates[d][1]) for d = 1:3)
    @test p.weight[1] == H._from_exact(T, Q(T(3 / 4)) * Q(mesh.tau)^2 * Q(r) * Q(major) * cell)
    invalid = ParticleSet{3,T}(length(p.weight); q = 0, m = 1)
    foreach(a -> fill!(a, NaN), (invalid.x..., invalid.v..., invalid.weight))
    unchanged = map(copy, (invalid.x..., invalid.v..., invalid.weight, invalid.id, invalid.tag))
    @test_throws ArgumentError load_toroidal_annulus_cold!(invalid, mesh; number_density = 1)
    @test isequal((invalid.x..., invalid.v..., invalid.weight, invalid.id, invalid.tag), unchanged)
    expected_density = density_reference(mesh, species, T)
    identities = leaves(st, species)
    @test init!(st, species) === st
    @test isequal(st.fields.n, expected_density)
    @test all(>(zero(T)), st.fields.n)
    @test st.last_endpoint.thermal_controller[1] > 0
    @test st.last_endpoint.thermal_controller[2] < 0
    initial = H._checkpoint_state(st, species)
    # A syntactically valid zero-step receipt must still describe the actual
    # contact, even before any completed interval exists.
    endpoint = st.last_endpoint
    st.last_endpoint = typeof(endpoint)(
        ntuple(
            i ->
                fieldnames(typeof(endpoint))[i] === :nu ? (zero(Q), zero(Q)) :
                getfield(endpoint, i),
            fieldcount(typeof(endpoint)),
        )...,
    )
    @test_throws ArgumentError step!(st, species, zero(T))
    @test isequal(st.fields, initial.fields)
    st.last_endpoint = endpoint
    @test isequal(H._checkpoint_state(st, species), initial)
    @test step!(st, species, -zero(T)) === st
    @test isequal(H._checkpoint_state(st, species), initial)
    @test_throws ArgumentError step!(st, species, -one(T))
    @test isequal(H._checkpoint_state(st, species), initial)
    # Deliberately exceed a measured incoming SAT frequency, reaching the
    # private coupled RHS rather than changing the public fixture.
    frequency = maximum(st.last_endpoint.nu)
    @test frequency > 0
    rejected = try
        step!(st, species, T(4 / frequency))
        nothing
    catch err
        err
    end
    @test rejected isa ArgumentError && occursin("SAT-only", sprint(showerror, rejected))
    @test isequal(H._checkpoint_state(st, species), initial)
    h = T(1 / 1024)
    @test step!(st, species, h) === st
    @test st.time == h && st.step == 1 && st.last_dt == h
    @test any(i -> !isequal(species[i].v, initial.species[i].v), 1:2)
    @test !isequal(st.beta, initial.beta)
    @test !isequal(st.fields.pe, initial.fields.pe)
    @test all(pair -> pair[1] === pair[2], zip(identities, leaves(st, species)))
    # Electrical contacts freeze the normal-flux trace on both radial faces.
    @test all(
        side -> all(
            pair -> Q(pair[1]) == Q(pair[2]),
            zip(st.beta[1][side, :, :], initial.beta[1][side, :, :]),
        ),
        (1, mesh.n[1]),
    )
    d = toroidal_annulus_diagnostics(st)
    @test iszero(d.accounting_defect)
    @test d.energy.total - d.initial_energy + d.cumulative_outward_work -
          d.cumulative_controller_work == d.cumulative_stage_defect + d.cumulative_rk_defect
    @test all(r -> r.divergence <= r.divergence_tolerance, st.last_report.stages)
    @test step!(st, species, 3h / 2) === st
    saved = H._checkpoint_state(st, species)
    mktempdir() do directory
        raw, archive = joinpath(directory, "annulus.bin"), joinpath(directory, "annulus.run")
        save_checkpoint(raw, st, species)
        archive_run(archive, st, species; rng_seed = 0)
        step!(st, species, 3h / 4)
        future = H._checkpoint_state(st, species)
        for format in (:raw, :archive)
            _, restored, populations = fixture(T)
            init!(restored, populations)
            retained = leaves(restored, populations)
            make_stale!(restored, populations)
            result =
                format === :raw ? load_checkpoint!(restored, populations, raw) :
                load_archive!(restored, populations, archive)
            @test result === restored
            @test isequal(H._checkpoint_state(restored, populations), saved)
            @test all(pair -> pair[1] === pair[2], zip(retained, leaves(restored, populations)))
            step!(restored, populations, 3h / 4)
            @test isequal(H._checkpoint_state(restored, populations), future)
        end
        for bad in (merge(future, (schema = 2,)), merge(future, (beta = st.beta,)))
            @test_throws ArgumentError H._restore_checkpoint_state!(st, species, bad)
            @test isequal(H._checkpoint_state(st, species), future)
        end
    end
end

# Electron volume entering the circular section through one face, divided by gamma - 1,
# and the same integral weighted with the plasma pressure.
function face_inflow(mesh, st, face)
    i, outward = face == 1 ? (1, -1) : (mesh.n[1], 1)
    rate = power = 0.0
    for j = 1:mesh.n[2], k = 1:mesh.n[3]
        theta, phi = 2 * mesh.op.coordinates[2][j], 2 * mesh.op.coordinates[3][k]
        normal = (cospi(theta) * cospi(phi), cospi(theta) * sinpi(phi), sinpi(theta))
        speed = outward * sum(c -> normal[c] * st.fields.ue[c][i, j, k], 1:3)
        area = (2 * pi)^2 * mesh.r[i] * mesh.R[i, j] * mesh.dx[2] * mesh.dx[3]
        inflow = max(-speed, 0.0) * area / (st.closure.γ - 1)
        rate += inflow
        power += inflow * st.fields.pe[i, j, k]
    end
    return (; rate, power)
end

# A hot inner and a cold outer bath that relax by `exponent` time constants per step.
function bath_fixture(h, exponent; options...)
    mesh, fixed, ions = fixture(Float64)
    init!(fixed, ions)
    inflow = map(face -> face_inflow(mesh, fixed, face), (1, 2))
    baths = map(inflow, (1 / 2, 1 / 16)) do flow, initial_temperature
        heat_capacity = flow.rate * h / (2 * exponent)
        (; number_density = 1 / 2, heat_capacity, initial_temperature)
    end
    _, st, species = fixture(Float64; pressure_reservoir = baths, options...)
    init!(st, species)
    opening = map(b -> b.heat_capacity * b.initial_temperature, baths)
    equilibrium = map((b, flow) -> 2 * b.heat_capacity * flow.power / flow.rate, baths, inflow)
    return st, species, opening, equilibrium
end

# `isequal` compares the bath record by identity, so compare its energies.
function bath_state(st, species)
    state = H._checkpoint_state(st, species)
    bath = state.pressure_bath
    return merge(state, (pressure_bath = (bath.opening, bath.energy),))
end

# The plasma moves by about 1e-8 in one step of 2^-34, so each bath sees a fixed inflow
# and RK4 multiplies its distance from equilibrium by the stability polynomial. A wall
# policy splits the step into two source halves.
@testset "Finite pressure baths relax and replay, $halves source stages per step" for (
    options,
    halves,
) in (
    ((;), 1),
    ((; particle_boundary = :specular), 2),
)
    h = 2.0^-34
    st, species, opening, equilibrium = bath_fixture(h, 1.0; options...)
    z = 1 / halves
    factor = (1 - z + z^2 / 2 - z^3 / 6 + z^4 / 24)^halves
    for count = 1:3
        step!(st, species, h)
        bath = toroidal_annulus_diagnostics(st).pressure_bath
        expected = @. equilibrium + (opening - equilibrium) * factor^count
        @test all(isapprox.(Float64.(bath.remaining_energy), expected; rtol = 1e-6))
        @test bath.cumulative_work_to_plasma[1] > 0 > bath.cumulative_work_to_plasma[2]
        @test iszero(bath.combined_accounting_defect)
    end
    mktempdir() do directory
        raw, archive = joinpath(directory, "bath.bin"), joinpath(directory, "bath.run")
        save_checkpoint(raw, st, species)
        archive_run(archive, st, species; rng_seed = 0)
        saved = bath_state(st, species)
        step!(st, species, h)
        for (load!, path) in ((load_checkpoint!, raw), (load_archive!, archive))
            restored, populations = bath_fixture(h, 1.0; options...)
            load!(restored, populations, path)
            @test isequal(bath_state(restored, populations), saved)
            step!(restored, populations, h)
            @test isequal(bath_state(restored, populations), bath_state(st, species))
        end
        _, fixed, ions = fixture(Float64; options...)
        init!(fixed, ions)
        @test_throws ArgumentError load_checkpoint!(fixed, ions, raw)
    end

    # The second stage of a much longer step would drain the hot bath below zero.
    small, markers = bath_fixture(h, 32.0; options...)
    before = bath_state(small, markers)
    @test_throws "negative or nonfinite trial energy" step!(small, markers, h)
    @test isequal(bath_state(small, markers), before)
    @test step!(small, markers, h / 64) === small
end

# Without homogeneous radial traces the SBP boundary term remains; with them
# (a special case) this reduces to the weighted divergence/gradient adjoint.
@testset "Weighted logical adjoint boundary work" begin
    T = Float64
    mesh = ToroidalAnnulusGrid((5, 5, 5); R0 = T(2), r_inner = T(1) / 2, r_outer = T(1), T)
    op = mesh.op
    rng = MersenneTwister(29)
    f = rand(rng, T, op.n)
    U = ntuple(_ -> rand(rng, T, op.n), 3)
    gradient = ntuple(_ -> zeros(T, op.n), 3)
    divergence = zeros(T, op.n)
    mixed_gradient!(gradient, f, op)
    mixed_divergence!(divergence, U, op)
    weights = T[op.sbp.H[i] * op.dx[2] * op.dx[3] for i = 1:op.n[1]]
    lhs = sum(weights[I[1]] * f[I] * divergence[I] for I in CartesianIndices(op.n))
    volume = -sum(weights[I[1]] * gradient[c][I] * U[c][I] for c = 1:3, I in CartesianIndices(op.n))
    transverse = op.dx[2] * op.dx[3]
    boundary =
        (sum(f[end, :, :] .* U[1][end, :, :]) - sum(f[1, :, :] .* U[1][1, :, :])) * transverse
    tol = T(1e-14)
    @test isapprox(
        lhs,
        volume + boundary;
        rtol = tol,
        atol = tol * max(one(T), abs(lhs), abs(volume), abs(boundary)),
    )
end

@testset "Ion heating deposits its work without net momentum" begin
    for T in (Float32, Float64), warm in (true, false)
        p = ParticleSet{3,T}(6; q = 1, m = 2)
        p.weight .= T[1, 2, 3, 1, 2, 3] ./ 4
        rng = Xoshiro(11)
        for v in p.v
            v .= T(0.1) .+ (warm ? randn(rng, T, 6) ./ 8 : zeros(T, 6))
        end
        work = Q(1 // 10)
        receipt = H._tah_ion_rf_deposit!(p, collect(1:6), work, Q(p.m), map(copy, p.v))
        # Correct rounding left less than 0.4 eps in an exact port over 300 seeds.
        @test receipt.ideal == work
        @test abs(receipt.stored - work) <= 4 * Q(eps(T))
        @test all(x -> abs(x) <= 4 * Q(eps(T)), receipt.momentum)
    end
end

@testset "Annulus metric matches the map Jacobian" begin
    T = Float64
    mesh = ToroidalAnnulusGrid((5, 5, 5); R0 = T(2), r_inner = T(1) / 2, r_outer = T(1), T)
    delta, tol = T(1e-5), T(1e-7)
    for point in ((T(1) / 8, T(1) / 5, T(1) / 3), (T(3) / 10, T(7) / 10, T(9) / 10))
        jacobian = zeros(T, 3, 3)
        for d = 1:3
            plus = ntuple(i -> i == d ? point[i] + delta : point[i], 3)
            minus = ntuple(i -> i == d ? point[i] - delta : point[i], 3)
            forward, backward = to_cartesian(mesh, plus), to_cartesian(mesh, minus)
            for row = 1:3
                jacobian[row, d] = (forward[row] - backward[row]) / (2delta)
            end
        end
        r = T(mesh.r_inner) + point[1]
        R = T(mesh.R0) + r * cospi(T(2) * point[2])
        expected = T(mesh.tau)^2 * r * R
        # The declared (r,theta,phi) order is left-handed relative to xyz.
        @test isapprox(det(jacobian), -expected; rtol = tol, atol = tol * expected)
    end
end

@testset "Orthogonal position rates equal the exact frame $T" for T in (Float32, Float64)
    mesh = ToroidalAnnulusGrid((5, 5, 7); R0 = T(2), r_inner = T(1) / 4, r_outer = T(1), T)
    rng = Xoshiro(31)
    exact(point, velocity) =
        let geo = H._tah_point_geometry(mesh, point)
            ntuple(
                c -> H._tah_round(
                    T,
                    H._tah_dot(geo.dual[c], map(Q, velocity)),
                    "rate";
                    preserve_nonzero = true,
                ),
                3,
            )
        end
    fast = 0
    for trial = 1:400
        point = (T(mesh.L[1]) * rand(rng, T), rand(rng, T), rand(rng, T))
        velocity = ntuple(_ -> T(ldexp(2rand(rng) - 1, rand(rng, -8:8))), 3)
        trial % 10 == 0 && (velocity = (zero(T), zero(T), velocity[3]))
        if trial % 10 == 5
            # The toroidal rate cancels exactly, which only the exact path settles.
            sine, cosine = sincospi(2point[3])
            velocity = (cosine, sine, velocity[3])
        end
        rates = H._tah_orthogonal_position_rate(mesh, point, velocity)
        rates === nothing || (fast += 1; @test rates === exact(point, velocity))
        @test H._tah_position_rate(mesh, point, velocity) === exact(point, velocity)
    end
    @test fast >= 320
    outside, unit = (T(-1), zero(T), zero(T)), (one(T), one(T), one(T))
    @test H._tah_orthogonal_position_rate(mesh, outside, unit) === nothing
    @test_throws ArgumentError H._tah_position_rate(mesh, outside, unit)
end

@testset "The first RK stage is the readiness evaluation" begin
    T = Float64
    _, st, species = fixture(T)
    init!(st, species)
    h = T(1 / 1024)
    step!(st, species, h)
    w = st.work
    observed = H._tah_ready(st, species)
    ready_rates = map(copy, H._tah_rate_arrays(w.endpoint_rate)[2:end])
    H._tah_copy!(w.old, species, st.beta, st.fields.pe)
    gain = H._tah_rf_instant_gain(st, st.time, st.rf_elapsed)
    fresh = H._tah_rhs!(w.rates[1], st, w.old, h, gain, H._tah_bath_energy(st.pressure_bath))
    @test isequal(fresh, observed)
    @test isequal(H._tah_rate_arrays(w.rates[1])[2:end], ready_rates)
    # An equal step takes the reused stage, an unequal one evaluates it.
    @test step!(st, species, h) === st
    @test step!(st, species, h / 2) === st
    d = toroidal_annulus_diagnostics(st)
    @test iszero(d.accounting_defect)
    @test d.energy.total - d.initial_energy + d.cumulative_outward_work -
          d.cumulative_controller_work == d.cumulative_stage_defect + d.cumulative_rk_defect
end

@testset "Vacuum toroidal flux supports a stationary annulus $T" for T in (Float32, Float64)
    tolerance = 45eps(T)
    _, st, p = annulus_equilibrium_fixture(T)
    init!(st, [p])
    zero_beta = map(copy, st.beta)
    zero_pressure = copy(st.fields.pe)
    zero_x = map(copy, p.x)
    zero_v = map(copy, p.v)
    step!(st, [p], T(1) / 64)
    @test maximum(maximum(abs, st.beta[c] - zero_beta[c]) for c = 1:3) <= tolerance
    @test maximum(abs, st.fields.pe - zero_pressure) <= tolerance
    @test maximum(maximum(abs, p.x[d] - zero_x[d]) for d = 1:3) <= tolerance
    @test maximum(maximum(abs, p.v[d] - zero_v[d]) for d = 1:3) <= tolerance
end

@testset "Zero-flow pressure reservoir source vanishes" begin
    T = Float64
    _, st, p = annulus_equilibrium_fixture(T; reservoirs = (zero(T), one(T)))
    init!(st, [p])
    before = copy(st.fields.pe)
    step!(st, [p], T(1) / 64)
    report = st.last_report.endpoint
    # The right face has no incoming flux; the left face only sees the
    # roundoff-level normal flow of the stationary state.
    @test report.nu[1] <= T(1e-6)
    @test report.nu[2] == 0
    @test abs(report.thermal_controller[1]) <= T(1e-15)
    @test report.thermal_controller[2] == 0
    @test st.fields.pe == before
end

@testset "An Ohm field of subnormal products is rejected $T" for T in (Float32, Float64)
    tiny = sqrt(floatmin(T)) / 1024
    mesh = ToroidalAnnulusGrid((3, 3, 3); R0 = T(2), r_inner = T(1 / 4), r_outer = T(1 / 2), T)
    p = ParticleSet{3,T}(18; q = one(T), m = one(T))
    load_toroidal_annulus_cold!(p, mesh; number_density = 1, velocity = (tiny, zero(T), zero(T)))
    beta0 = toroidal_annulus_vacuum_flux(mesh; strength = tiny)
    st = ToroidalAnnulusHybridPIC(mesh, [p]; beta0)
    @test_throws "underflows" init!(st, [p])
    @test !st.initialized && st.beta == beta0
end
end
