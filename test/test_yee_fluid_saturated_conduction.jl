module YeeFluidSaturatedConductionTests
using HybridPlasmaPIC, Test
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

# Run the production scalar heat map and collect stored energies and exact
# face transfers. `limit` is the represented saturation factor or nothing.
function heat_map(before, density, γ, κ, h, dx, mass, limit, ::Type{T}) where {T}
    count = length(before)
    stored = Vector{T}(undef, count)
    faces = Vector{Q}(undef, count)
    saturation = limit === nothing ? nothing : Q(limit)^2 / Q(mass)
    result = H._yee_electron_heat_map(
        before,
        density,
        γ,
        κ,
        h,
        dx,
        T;
        saturation,
    ) do i, value, face
        stored[i] = value
        faces[i] = face
    end
    return result, stored, faces
end

# Independent 256-bit reference for H_cl*H_cap/(H_cap+|H_cl|) with
# H_cap = dt*α*p_hot*sqrt(θ_hot/m), from the represented inputs.
function reference_faces(before, density, γ, κ, h, dx, mass, limit)
    setprecision(BigFloat, 256) do
        B = BigFloat
        count = length(before)
        γ1 = B(γ) - 1
        θ = [γ1 * B(before[i]) / B(density[i]) for i = 1:count]
        transfer, cap = zeros(B, count), zeros(B, count)
        for i = 1:count
            j = i == count ? 1 : i + 1
            classical = B(h) * B(κ) * (θ[i] - θ[j]) / B(dx)
            hot = θ[i] > θ[j] ? i : j
            cap[i] = B(h) * B(limit) * γ1 * B(before[hot]) * sqrt(θ[hot] / B(mass))
            transfer[i] = classical * cap[i] / (cap[i] + abs(classical))
        end
        return transfer, cap
    end
end

function close_to(value::Q, reference::BigFloat, tolerance)
    setprecision(BigFloat, 256) do
        abs(BigFloat(value) - reference) <= tolerance * abs(reference)
    end
end

function periodic_ideal(before, faces, dx)
    count = length(before)
    return [
        Q(before[i]) + (faces[i == 1 ? count : i - 1] - faces[i]) / dx for i = 1:count
    ]
end

function fluid(::Type{T}; limit = T(1 // 2), κ = T(2)) where {T}
    g = YeeGrid((8,), (T(8),); boundaries = (:periodic,))
    model = YeeColdElectronFluid(
        g;
        ion_charge = ones(T, 8),
        electron_mass = one(T),
        adiabatic_index = T(3 // 2),
        electron_conductivity = κ,
        electron_heat_flux_limit = limit,
    )
    model.density .= one(T)
    model.internal_energy .= T[2, 2, 2, 1 // 2, 1 // 2, 1 // 2, 1 // 2, 2]
    init!(model)
    return model
end

function public_state(model)
    return deepcopy((
        model.density,
        model.internal_energy,
        model.momentum,
        model.fields.E,
        model.fields.B,
        model.last_impulse,
        model.time[],
        model.step[],
        model.last_dt[],
    ))
end

@testset "Yee fluid saturated scalar heat ($T)" for T in (Float32, Float64)
    @testset "face transfers match the harmonic hot-donor reference" begin
        before = T[1 // 5, 1 // 5, 3, 1 // 4, 1 // 4]
        density = T[1, 9 // 10, 11 // 10, 1, 1]
        γ, κ, mass, limit = T(5 // 3), one(T), T(1 // 4), T(3 // 10)
        h, dx = Q(T(1 // 20)), Q(T(1 // 2))
        result, stored, faces = heat_map(before, density, γ, κ, h, dx, mass, limit, T)
        transfer, cap = reference_faces(before, density, γ, κ, h, dx, mass, limit)
        for i in eachindex(faces)
            @test close_to(faces[i], transfer[i], 4eps(T))
            @test setprecision(() -> abs(BigFloat(faces[i])) < cap[i], BigFloat, 256)
        end
        fractions = setprecision(() -> (transfer ./ cap) .^ 2, BigFloat, 256)
        @test close_to(result.cap_fraction_squared, maximum(fractions), 8eps(T))
        @test 0 < result.cap_fraction_squared < 1
        # The hot node limits both of its faces in this profile.
        @test maximum(fractions) > 1 // 10
        # Equal temperatures on face 4 carry no heat and no cap demand.
        @test iszero(faces[4])

        ideal = periodic_ideal(before, faces, dx)
        @test sum(ideal) == sum(Q, before)
        @test result.storage == dx * sum(Q(stored[i]) - Q(before[i]) for i in eachindex(before))
        for i in eachindex(stored)
            @test stored[i] > zero(T)
            @test abs(Q(stored[i]) - ideal[i]) <= Q(eps(T)) * abs(ideal[i])
        end
    end

    @testset "classical, saturated and zero limits" begin
        before = T[1 // 5, 1 // 5, 3, 1 // 4, 1 // 4]
        density = T[1, 9 // 10, 11 // 10, 1, 1]
        γ, κ, mass = T(5 // 3), one(T), T(1 // 4)
        h, dx = Q(T(1 // 20)), Q(T(1 // 2))
        linear, _, linear_faces = heat_map(before, density, γ, κ, h, dx, mass, nothing, T)
        @test iszero(linear.cap_fraction_squared)

        wide, _, wide_faces = heat_map(before, density, γ, κ, h, dx, mass, T(1e12), T)
        for i in eachindex(wide_faces)
            @test abs(wide_faces[i] - linear_faces[i]) <= abs(linear_faces[i]) // 10^9
        end
        @test wide.cap_fraction_squared < Q(1 // 10^18)

        tight_limit = T(1e-8)
        tight, _, tight_faces = heat_map(before, density, γ, κ, h, dx, mass, tight_limit, T)
        _, tight_cap = reference_faces(before, density, γ, κ, h, dx, mass, tight_limit)
        setprecision(BigFloat, 256) do
            for i in eachindex(tight_faces)
                if iszero(linear_faces[i])
                    @test iszero(tight_faces[i])
                    continue
                end
                ratio = abs(BigFloat(tight_faces[i])) / tight_cap[i]
                @test ratio < 1
                @test 1 - ratio < 1e-6
            end
        end
        @test 1 - tight.cap_fraction_squared < Q(1 // 10^6)
        @test tight.cap_fraction_squared < 1

        zero_heat, zero_stored, zero_faces =
            heat_map(before, density, γ, zero(T), h, dx, mass, T(1 // 2), T)
        @test all(iszero, zero_faces)
        @test iszero(zero_heat.storage) && iszero(zero_heat.cap_fraction_squared)
        @test isequal(zero_stored, before)
    end

    @testset "positivity at the unchanged diffusion bound" begin
        # 2*dt*κ*(γ-1)/dx is just below dx*min(n) = 1, leaving the smallest
        # positive center weight 1-2c of the linear map.
        before = T[1 // 1000, 4, 1 // 1000, 4]
        density = ones(T, 4)
        γ, mass, h, dx = T(3 // 2), one(T), Q(1 // 2), Q(1)
        κ = prevfloat(T(2))
        _, linear_stored, _ = heat_map(before, density, γ, κ, h, dx, mass, nothing, T)
        limited, limited_stored, limited_faces =
            heat_map(before, density, γ, κ, h, dx, mass, T(1 // 10), T)
        @test all(>(zero(T)), linear_stored)
        @test all(>(zero(T)), limited_stored)
        @test 0 < limited.cap_fraction_squared < 1
        # A local temperature maximum loses less heat through limited faces.
        @test limited_stored[2] >= linear_stored[2]
        @test limited_stored[4] >= linear_stored[4]
        @test sum(periodic_ideal(before, limited_faces, dx)) == sum(Q, before)
        @test_throws ArgumentError heat_map(before, density, γ, T(2), h, dx, mass, T(1 // 10), T)
    end

    @testset "constructor admission" begin
        g = YeeGrid((4,), (T(4),); boundaries = (:periodic,))
        build(; kwargs...) =
            YeeColdElectronFluid(g; ion_charge = ones(T, 4), electron_mass = one(T), kwargs...)
        @test_throws ArgumentError build(
            ten_moment = true,
            electron_conductivity = one(T),
            electron_heat_flux_limit = T(1 // 2),
        )
        @test_throws ArgumentError build(
            electron_conductivity = one(T),
            electron_heat_flux_limit = T(1 // 2),
        )
        @test_throws ArgumentError build(
            adiabatic_index = T(3 // 2),
            electron_heat_flux_limit = T(1 // 2),
        )
        for bad in (0, -1, T(-0.0), Inf, NaN)
            @test_throws ArgumentError build(
                adiabatic_index = T(3 // 2),
                electron_conductivity = one(T),
                electron_heat_flux_limit = bad,
            )
        end
        # A positive limit that rounds to zero in the grid precision is rejected.
        @test_throws ArgumentError build(
            adiabatic_index = T(3 // 2),
            electron_conductivity = one(T),
            electron_heat_flux_limit = BigFloat(2)^-2000,
        )
        accepted = build(
            adiabatic_index = T(3 // 2),
            electron_conductivity = one(T),
            electron_heat_flux_limit = 1 // 2,
        )
        @test accepted._conduction.saturation === T(1 // 2)
        linear = build(adiabatic_index = T(3 // 2), electron_conductivity = one(T))
        @test linear._conduction.saturation === nothing
        @test H._electron_fluid_checkpoint_policy(linear) == (5, :periodic_conducting_euler_v5)
        adiabatic = build(adiabatic_index = T(3 // 2))
        @test adiabatic._conduction === nothing
        @test H._electron_fluid_checkpoint_policy(adiabatic) == (4, :periodic_adiabatic_euler_v4)
        @test H._electron_fluid_checkpoint_policy(accepted) ==
              (15, :periodic_saturated_conducting_euler_v15)
    end

    @testset "stepping, diagnostics and schema 15 restart" begin
        model = fluid(T)
        unstepped = yee_cold_electron_diagnostics(model)
        @test iszero(unstepped.conduction.last_max_cap_fraction_squared)
        dt = T(1 // 10)
        step!(model, dt)
        step!(model, dt)
        @test all(>(zero(T)), model.internal_energy)

        # Heat leaves density unchanged, so the published density and
        # preconduction energy reproduce the last heat-map inputs.
        before = copy(model._conduction.before)
        transfer, cap = reference_faces(
            before,
            model.density,
            model.adiabatic_index,
            T(2),
            Q(dt),
            Q(only(model.g.dx)),
            model.electron_mass,
            T(1 // 2),
        )
        report = yee_cold_electron_diagnostics(model).conduction
        for i in eachindex(transfer)
            @test close_to(report.last_face_energy[i], transfer[i], 4eps(T))
        end
        fractions = setprecision(() -> (transfer ./ cap) .^ 2, BigFloat, 256)
        @test close_to(report.last_max_cap_fraction_squared, maximum(fractions), 8eps(T))
        @test 1 // 10 < report.last_max_cap_fraction_squared < 1

        state = H._checkpoint_state(model)
        @test state.schema_version == 15
        @test state.integrator_policy === :periodic_saturated_conducting_euler_v15
        @test state.config.electron_heat_flux_limit === T(1 // 2)
        @test state.config.scalar_heat_limiter === :harmonic_hot_donor_v1

        mktempdir() do dir
            path = joinpath(dir, "saturated.jls")
            @test save_checkpoint(path, model) == path

            restored = fluid(T)
            load_checkpoint!(restored, path)
            @test isequal(public_state(restored), public_state(model))
            @test isequal(restored._conduction.before, model._conduction.before)
            @test yee_cold_electron_diagnostics(restored) == yee_cold_electron_diagnostics(model)
            step!(model, dt)
            step!(restored, dt)
            @test isequal(public_state(restored), public_state(model))

            # Unsaturated destinations keep their own schema and reject the file
            # before any public state changes.
            linear = fluid(T; limit = nothing)
            @test H._checkpoint_state(linear).schema_version == 5
            snapshot = public_state(linear)
            @test_throws ArgumentError(
                "unsupported cold-electron checkpoint schema or stage policy",
            ) load_checkpoint!(linear, path)
            @test isequal(public_state(linear), snapshot)

            # A matching configuration with a different factor fails the
            # restored heat-map replay without writing the destination.
            other = fluid(T; limit = T(3 // 5))
            saved = H._checkpoint_state(restored)
            forged = merge(
                saved,
                (config = merge(saved.config, (electron_heat_flux_limit = T(3 // 5),)),),
            )
            snapshot = public_state(other)
            @test_throws ArgumentError(
                "electron conductive internal energy differs from its face update",
            ) H._restore_checkpoint_state!(other, forged)
            @test isequal(public_state(other), snapshot)
        end
    end
end

end
