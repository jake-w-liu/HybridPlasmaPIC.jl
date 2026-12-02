module ToroidalAnnulusHybridTests
using Test
using Random
using LinearAlgebra
using HybridPlasmaPIC
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

function fixture(::Type{T}) where {T}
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
        pressure_reservoir = (T(1 / 4), T(1 / 32)),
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
    for T in (Float32, Float64)
        @testset "$T" begin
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
            marker = ntuple(
                d -> H._from_exact(
                    T,
                    (Q(mesh.op.coordinates[d][1]) + Q(mesh.op.coordinates[d][2])) / 2,
                ),
                3,
            )
            @test ntuple(d -> p.x[d][1], 3) == marker
            r = H._from_exact(T, Q(mesh.r_inner) + Q(marker[1]))
            major = H._from_exact(T, Q(mesh.R0) + Q(r) * Q(cospi(T(2) * marker[2])))
            cell = prod(Q(mesh.op.coordinates[d][2]) - Q(mesh.op.coordinates[d][1]) for d = 1:3)
            @test p.weight[1] ==
                  H._from_exact(T, Q(T(3 / 4)) * Q(mesh.tau)^2 * Q(r) * Q(major) * cell)
            invalid = ParticleSet{3,T}(length(p.weight); q = 0, m = 1)
            foreach(a -> fill!(a, NaN), (invalid.x..., invalid.v..., invalid.weight))
            unchanged =
                map(copy, (invalid.x..., invalid.v..., invalid.weight, invalid.id, invalid.tag))
            @test_throws ArgumentError load_toroidal_annulus_cold!(
                invalid,
                mesh;
                number_density = 1,
            )
            @test isequal(
                (invalid.x..., invalid.v..., invalid.weight, invalid.id, invalid.tag),
                unchanged,
            )
            expected_density = density_reference(mesh, species, T)
            identities = leaves(st, species)
            @test init!(st, species) === st
            @test isequal(st.fields.n, expected_density)
            @test all(>(zero(T)), st.fields.n)
            @test st.last_endpoint.thermal_controller[1] > 0
            @test st.last_endpoint.thermal_controller[2] < 0
            initial = H._checkpoint_state(st, species)
            # A syntactically valid zero-step receipt must still describe the
            # actual contact, even before any completed interval exists.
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
            # Deliberately exceed a measured incoming SAT frequency, reaching
            # the private coupled RHS rather than changing the public fixture.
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
                raw, archive =
                    joinpath(directory, "annulus.bin"), joinpath(directory, "annulus.run")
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
                    @test all(
                        pair -> pair[1] === pair[2],
                        zip(retained, leaves(restored, populations)),
                    )
                    step!(restored, populations, 3h / 4)
                    @test isequal(H._checkpoint_state(restored, populations), future)
                end
                @test_throws ArgumentError H._restore_checkpoint_state!(
                    st,
                    species,
                    merge(future, (schema = 2,)),
                )
                @test isequal(H._checkpoint_state(st, species), future)
                @test_throws ArgumentError H._restore_checkpoint_state!(
                    st,
                    species,
                    merge(future, (beta = st.beta,)),
                )
                @test isequal(H._checkpoint_state(st, species), future)
            end
        end
    end
end

@testset "Weighted logical adjoint on the annulus quadrature" begin
    for T in (Float32, Float64)
        mesh = ToroidalAnnulusGrid((5, 5, 5); R0 = T(2), r_inner = T(1) / 2, r_outer = T(1), T)
        op = mesh.op
        rng = MersenneTwister(23)
        f = rand(rng, T, op.n)
        U = ntuple(_ -> rand(rng, T, op.n), 3)
        # The homogeneous radial-trace subspace removes the SBP boundary term,
        # leaving the exact weighted divergence/gradient adjoint identity.
        f[1, :, :] .= zero(T)
        f[end, :, :] .= zero(T)
        U[1][1, :, :] .= zero(T)
        U[1][end, :, :] .= zero(T)
        gradient = ntuple(_ -> zeros(T, op.n), 3)
        divergence = zeros(T, op.n)
        mixed_gradient!(gradient, f, op)
        mixed_divergence!(divergence, U, op)
        weights = T[op.sbp.H[i] * op.dx[2] * op.dx[3] for i = 1:op.n[1]]
        lhs = sum(weights[I[1]] * f[I] * divergence[I] for I in CartesianIndices(op.n))
        rhs =
            -sum(weights[I[1]] * gradient[c][I] * U[c][I] for c = 1:3, I in CartesianIndices(op.n))
        tol = T === Float32 ? T(1e-6) : T(1e-14)
        @test isapprox(lhs, rhs; rtol = tol, atol = tol * max(one(T), abs(lhs), abs(rhs)))
    end
end

@testset "Weighted logical adjoint boundary work" begin
    for T in (Float32, Float64)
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
        volume =
            -sum(weights[I[1]] * gradient[c][I] * U[c][I] for c = 1:3, I in CartesianIndices(op.n))
        transverse = op.dx[2] * op.dx[3]
        boundary =
            (sum(f[end, :, :] .* U[1][end, :, :]) - sum(f[1, :, :] .* U[1][1, :, :])) * transverse
        tol = T === Float32 ? T(1e-6) : T(1e-14)
        @test isapprox(
            lhs,
            volume + boundary;
            rtol = tol,
            atol = tol * max(one(T), abs(lhs), abs(volume), abs(boundary)),
        )
    end
end

@testset "Annulus metric matches the map Jacobian" begin
    for T in (Float32, Float64)
        mesh = ToroidalAnnulusGrid((5, 5, 5); R0 = T(2), r_inner = T(1) / 2, r_outer = T(1), T)
        delta = T === Float32 ? T(1e-3) : T(1e-5)
        tol = T === Float32 ? T(1e-3) : T(1e-7)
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
end

@testset "Vacuum toroidal flux supports a stationary annulus" begin
    # Float32 currently rejects this near-equilibrium through the documented
    # original-product Ohm source-risk policy once roundoff ion flows fall
    # below floatmin; that limitation is recorded, not bypassed here.
    T = Float64
    _, st, p = annulus_equilibrium_fixture(T)
    init!(st, [p])
    zero_beta = map(copy, st.beta)
    zero_pressure = copy(st.fields.pe)
    zero_x = map(copy, p.x)
    zero_v = map(copy, p.v)
    step!(st, [p], T(1) / 64)
    @test maximum(maximum(abs, st.beta[c] - zero_beta[c]) for c = 1:3) <= T(1e-14)
    @test maximum(abs, st.fields.pe - zero_pressure) <= T(1e-14)
    @test maximum(maximum(abs, p.x[d] - zero_x[d]) for d = 1:3) <= T(1e-14)
    @test maximum(maximum(abs, p.v[d] - zero_v[d]) for d = 1:3) <= T(1e-14)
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

@testset "Electrical contacts freeze the normal flux trace" begin
    T = Float64
    _, st, p = annulus_equilibrium_fixture(T)
    init!(st, [p])
    left = copy(st.beta[1][1, :, :])
    right = copy(st.beta[1][end, :, :])
    step!(st, [p], T(1) / 64)
    @test all(iszero, left)
    @test all(iszero, right)
    @test st.beta[1][1, :, :] == left
    @test st.beta[1][end, :, :] == right
end

@testset "Rejected Float32 source-risk stage preserves public state" begin
    T = Float32
    _, st, p = annulus_equilibrium_fixture(T)
    init!(st, [p])
    before = H._checkpoint_state(st, [p])
    time, step, dt, report = st.time, st.step, st.last_dt, st.last_report
    @test_throws ArgumentError step!(st, [p], T(1) / 64)
    @test isequal(H._checkpoint_state(st, [p]), before)
    @test st.time == time
    @test st.step == step
    @test st.last_dt == dt
    @test st.last_report === report
end
end
