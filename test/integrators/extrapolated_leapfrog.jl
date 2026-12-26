# The pressure of evolving electrons in the steps of the hybrid model.
using HybridPlasmaPIC, Test, Main.TestSupport
const H = HybridPlasmaPIC
const Q = H._exact_rational
include("../models/support/saved_states.jl")
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

# Four cells of a periodic box of the length 2pi hold ions of the density one, which are so
# heavy that their drift along x never changes. The electron pressure 1 + real(c*WAVE) is a wave
# of the wavenumber one, and the complex number c obeys an ordinary differential equation.
const CELL, DRIFT, TILTED = pi / 2, 2.0, (0.6, 0.48, 0.64)
const TURN = [1, im, -1, -im] # This is cis(x).
const WAVE = [1 - im, 1 + im, -1 + im, -1 - im] # This is sqrt(2)*cis(x - pi/4).

function plasma(
    closure;
    c = 0.5,
    p = 1 .+ real.(c .* WAVE),
    drift = DRIFT,
    field = TILTED,
    scale = 1,
    options...,
)
    g = FourierGrid((4,), (2pi * scale,))
    ions = ParticleSet{1,Float64}(4; m = 2.0^60)
    load_lattice!(ions, (0.0,), g.L, g.n)
    set_density_weight!(ions, 1, g)
    fill!(ions.v[1], drift)
    st = HybridStepper(g, HybridModel(closure; options...), CIC(), 4)
    foreach((B, value) -> B .= value, st.fields.B, field)
    st.fields.pe .= p
    # The wave of the parallel pressure of gyrotropic electrons is a quarter period ahead.
    closure isa EvolvingCGLElectrons && (st.fields.cgl_dp .= 1 .+ real.(im * c .* WAVE))
    return init!(st, ions), ions
end

function runge_kutta(rate, y, h)
    first = rate(y)
    second = rate(y + h / 2 * first)
    third = rate(y + h / 2 * second)
    return y + h / 6 * (first + 2second + 2third + rate(y + h * third))
end

close_to(values, expected) = all(isapprox.(values, expected; atol = 64eps()))

# The drift carries the pressure along, and conduction damps it.
drifting(damping) = (c, h) -> runge_kutta(c -> -(im * DRIFT + damping) * c, c, h)

# One over the limited heat flux is one over the classical flux plus one over the saturated flux.
const LIMIT = (; electron_mass = 1 / 4, alpha = 0.3)
heat_flux(κ, gradient, p) = inv(inv(κ * gradient) + inv(0.3 * p * sqrt(4p)))

# At a real c the pressure is 1 + c at two neighboring nodes and 1 - c at the others, and its
# gradient has the size c everywhere. `share` is the part of the flux along x.
spectral(κ, share = 1) =
    (c, h) ->
        runge_kutta(c -> -2 / 3 * share * sum(p -> heat_flux(κ(p), c, p), (1 + c, 1 - c)) / 2, c, h)

# Heat crosses every second face. The hot side limits it, and each half of a substep is one
# step of the strong-stability-preserving Runge-Kutta method of the second order.
through_faces(κ) = function (c, h)
    euler(c) = c - h / 2 * 2 / 3 / CELL * heat_flux(κ(c), 2c / CELL, 1 + c)
    for _ = 1:2
        c = (c + euler(euler(c))) / 2
    end
    return c
end

const REST = (; drift = 0)
const CASES = (
    ideal = (EvolvingElectrons(5 / 3), drifting(0), (;)),
    gyrotropic = (EvolvingCGLElectrons(), drifting(0), (; field = (1, 0, 0))),
    conducting = (ConductingElectrons(5 / 3; κ = 3), drifting(2), (;)),
    # The field makes the angle with cosine 0.6 with x.
    field_aligned = (
        FieldAlignedConductingElectrons(5 / 3; κ_parallel = 3, κ_perpendicular = 0.5),
        drifting(2 / 3 * (0.5 + 2.5 * 0.36)),
        (;),
    ),
    isotropic = (
        FieldAlignedConductingElectrons(5 / 3; κ_parallel = 3, κ_perpendicular = 3),
        drifting(2),
        (;),
    ),
    limited = (FluxLimitedConductingElectrons(5 / 3; kappa = 3, LIMIT...), spectral(p -> 3), REST),
    field_aligned_limited = (
        FieldAlignedFluxLimitedConductingElectrons(5 / 3; κ_parallel = 5, LIMIT...),
        spectral(p -> 3, 0.6),
        REST,
    ),
    field_aligned_Spitzer = (
        FieldAlignedSpitzerConductingElectrons(5 / 3; κ_parallel = 5, LIMIT...),
        spectral(p -> 3p^2.5, 0.6),
        REST,
    ),
    faces = (
        FaceFluxLimitedConductingElectrons(5 / 3; kappa = 3, LIMIT...),
        through_faces(c -> 3),
        REST,
    ),
    # The conductivity of a face contains 4*T1*T2/(T1 + T2)^2.
    joint_faces = (
        JointFaceFluxLimitedConductingElectrons(5 / 3; kappa_parallel = 3, LIMIT...),
        through_faces(c -> 3 * (1 - c^2)),
        REST,
    ),
    # A face also takes the mean of the conductivities at its two temperatures.
    joint_Spitzer = (
        JointFaceFluxLimitedConductingElectrons(
            5 / 3;
            kappa_parallel = 3,
            reference_temperature = 1.2,
            LIMIT...,
        ),
        through_faces(c -> 3 * (1 - c^2) * sum(p -> min(1, p / 1.2)^2.5, (1 + c, 1 - c)) / 2),
        REST,
    ),
)

const IDEAL, CONDUCTING, LIMITED, FACES =
    first.((CASES.ideal, CASES.conducting, CASES.limited, CASES.faces))

@testset "The pressure of the electrons obeys its reduced equation, $name" for name in keys(CASES)
    closure, substep, options = CASES[name]
    (; drift, field) = merge((; drift = DRIFT, field = TILTED), options)
    st, ions = plasma(closure; options...)
    c = 0.5
    for (h, NB) in ((1 / 8, 2), (1 / 16, 1))
        step!(st, ions, h; NB)
        for _ = 1:NB
            c = substep(c, h / NB)
        end
        (; pe, E, B) = st.fields
        @test close_to(pe, 1 .+ real.(c .* WAVE))
        # E = -u x B - grad(p) with the parallel pressure of gyrotropic electrons.
        @test close_to(E[1], imag.((name === :gyrotropic ? im * c : c) .* WAVE))
        @test close_to(E[2], drift * field[3]) && close_to(E[3], -drift * field[2])
        @test B == fill.(field, 4)
    end
    check_restart(() -> plasma(closure; options...), (st, ions) -> step!(st, ions, 1 / 16))
end

@testset "A damaged record of the electrons is refused" begin
    merged(; fields...) = record -> merge(record, values(fields))
    first_E(name) = record -> merge(record, (; name => (record.B[1], record.E[2], record.E[3])))
    unstepped(name) = plasma(CASES[name][1]; CASES[name][3]...)
    function stepped(name)
        st, ions = unstepped(name)
        step!(st, ions, 1 / 8)
        return st, ions
    end
    conducting = [
        "checkpoint pe must be stored as Array" => put(p -> view(p, :), :pe),
        "checkpoint electron pressure must be finite and nonnegative" => put(-, :pe, 1),
        "unsupported electron conduction checkpoint policy" =>
            put(3, :conduction_policy_version),
        "checkpoint transport_policy_version 2 ≠ 1" => put(2, :transport_policy_version),
        "conduction tags require a flux-limited closure" => merged(; conduction_saturation = 0),
        "Eforce must be stored as three Array" => put(E -> E[1:2], :Eforce),
        "transport ion force must be finite" => put(NaN, :Eforce, 1, 1),
        "Eforce must not alias other saved fields" => first_E(:Eforce),
        "scalar checkpoint populations require q = 1" => put(2.0, :q),
    ]
    field_aligned = [
        "unsupported field-aligned conduction checkpoint" => put(:x, :conduction_direction),
        "field-aligned checkpoint field must be finite" => put(NaN, :E, 1, 1),
        "nonzero magnetic direction" => put(B -> zero.(B), :B),
    ]
    limited = [
        "unsupported flux-limited conduction checkpoint" => put(:x, :conduction_saturation),
        "flux-limited checkpoint field must be finite" => put(NaN, :E, 1, 1),
        "positive pressure or a wholly cold state" => put(0.0, :pe, 1),
    ]
    history(new, path...) = put(new, :conduction_history, path...)
    faces = [
        "unsupported face flux-limited conduction" => put(:x, :conduction_admission),
        "face flux-limited checkpoint field must be finite" => put(NaN, :E, 1, 1),
        "checkpoint fields must be independent" => first_E(:E),
        "must match the accepted step" => history(raise, :step),
        "energy, entropy or cap receipt" => history(one, :last, :cap_fraction_squared),
        "map or warming counts" => history(raise, :last, :finite_entropy_maps),
        "two maps per subcycle" => history(raise, :last, :maps),
        "lacks a finite entropy domain" => history(zero, :last, :finite_entropy_maps),
        "inconsistent face-conduction" => history(n -> n + 2, :last, :maps),
        "must equal its cumulative history" => history(raise, :cumulative, :storage_energy),
    ]
    energy(new, path...) = put(new, :gyrotropic_history, path...)
    gyrotropic = [
        "unsupported gyrotropic pressure" => put(:x, :gyrotropic_policy),
        "require ordinary matching Arrays" => put(p -> view(p, :), :parallel_pressure),
        "gyrotropic electric field must be finite" => put(NaN, :E, 1, 1),
        "require unit ion charge" => put(2.0, :q),
        "initialize the evolving gyrotropic pressure" => energy(nothing),
        "invalid gyrotropic initial energy" => energy(zero, :initial_energy),
        "invalid gyrotropic pressure work receipt" => energy(raise, :last, :rk_defect),
        "must match cumulative history" => energy(raise, :cumulative, :force_work),
        "disagree with their energy history" => energy(raise, :initial_energy),
    ]
    for (name, cases) in pairs((; conducting, field_aligned, limited, faces, gyrotropic))
        check_damage(stepped(name), cases...)
    end
    # Keep the last RK balance but make its opening pressure energy zero.
    st, ions = stepped(:gyrotropic)
    step!(st, ions, 1 / 16)
    report = gyrotropic_electron_diagnostics(st)
    change = energy(report.internal_energy, :last, :pressure_energy_change)
    defect = report.internal_energy - report.history.last.pressure_rate_work
    altered = change ∘ energy(defect, :last, :rk_defect)
    check_damage((st, ions), "positive preceding pressure energy" => altered)
    # Two maps in the first step and four in the second. Even if the latest
    # and cumulative records each look valid, their difference must account
    # for the first step, including its two positive entropy changes.
    for name in (:faces, :joint_faces)
        run = stepped(name)
        step!(run..., 1 / 8; NB = 2)
        report = face_flux_conduction_diagnostics(first(run))
        @test (report.last.maps, report.cumulative.maps) == (4, 6)
        @test report.last.finite_entropy_maps == 4
        @test report.cumulative.finite_entropy_maps == 6
        @test first(report.cumulative.finite_entropy_bounds) > 0
        lost = h -> H._FaceConductionHistory(h.step, h.last, h.last)
        check_damage(
            run,
            "inconsistent face-conduction" => history(lost),
            "map or warming counts" => history(lower, :last, :finite_entropy_maps),
            "map or warming counts" => history(raise, :cumulative, :warmed_cells),
            "entropy bounds disagree" => history(2, :cumulative, :negative_entropy_maps),
        )
    end
    fresh = "unstepped face conduction has no thermal maps" => history(n -> n + 2, :last, :maps)
    check_damage(unstepped(:faces), fresh)
    fresh = "unadvanced gyrotropic pressure history" => energy(raise, :last, :force_work)
    check_damage(unstepped(:gyrotropic), fresh)
end

@testset "The diagnostics measure how conduction evens out the temperature" begin
    c, saturated = 1 / 2, p -> 0.3 * p * sqrt(4p)
    # The part of the flux along x and the size of the flux where the pressure is p.
    for (name, share, flux) in (
        (:isotropic, 1, p -> 3c),
        (:field_aligned, 0.5 + 2.5 * 0.36, p -> c),
        (:limited, 1, p -> heat_flux(3, c, p)),
        (:field_aligned_limited, 0.6, p -> heat_flux(3, c, p)),
        (:field_aligned_Spitzer, 0.6, p -> heat_flux(3p^2.5, c, p)),
    )
        report = electron_conduction_diagnostics(plasma(CASES[name][1]; c, drift = 0)...)
        hot, cold = 1 + c, 1 - c
        F, f = flux(hot), flux(cold)
        @testset let case = name
            @test (report.scope, report.time, report.step) == (:instantaneous, 0, 0)
            # The mean flux enters every node, because the wave has only one wavelength.
            @test report.channel_dissipation ≈ 2CELL * share * c * (F + f) rtol = 64eps()
            @test report.variance_rate ≈ -2 / 3 * report.channel_dissipation rtol = 64eps()
            @test abs(report.adjoint_defect) <= 64eps()
            @test abs(report.internal_energy_rate) <= 64eps()
            if haskey(report, :entropy_rate)
                target = 2CELL * share * c * (F / hot^2 + f / cold^2)
                rate = CELL * share * (F + f) * (1 / cold - 1 / hot)
                fraction = max(F / saturated(hot), f / saturated(cold))^2
                @test report.entropy_domain === :positive
                @test report.entropy_target ≈ target rtol = 64eps()
                @test report.entropy_rate ≈ rate rtol = 64eps()
                @test report.max_constitutive_cap_fraction_squared ≈ fraction rtol = 64eps()
                @test report.max_prepared_cap_fraction_squared ≈ fraction rtol = 64eps()
                defects = report.entropy_chain_defect + report.entropy_adjoint_defect
                @test target + defects ≈ rate rtol = 64eps()
                @test abs(report.entropy_adjoint_defect) <= 64eps()
            end
        end
    end
    # A temperature wave of the size 1/8 with the conductivity 3 loses 12/8^2.
    report = electron_conduction_diagnostics(plasma(CASES.isotropic[1]; c = 1 / 8, drift = 0)...)
    @test report.channel_dissipation ≈ 12CELL / 64 rtol = 64eps()
    # However well the electrons conduct, they carry no more than the saturated flux.
    best = FluxLimitedConductingElectrons(5 / 3; kappa = floatmax(), LIMIT...)
    report = electron_conduction_diagnostics(plasma(best; c, drift = 0)...)
    @test report.channel_dissipation ≈ 2CELL * c * (saturated(1 + c) + saturated(1 - c)) rtol =
        64eps()
    # Without a preferred direction the field does not matter.
    equal = (; κ_parallel = 3, κ_perpendicular = 3)
    isotropic = FieldAlignedFluxLimitedConductingElectrons(5 / 3; equal..., LIMIT...)
    report = electron_conduction_diagnostics(plasma(isotropic; c, drift = 0)...)
    flux = heat_flux(3, c, 1 + c) + heat_flux(3, c, 1 - c)
    @test report.channel_dissipation ≈ 2CELL * c * flux rtol = 64eps()
    # At the temperatures 1, 4, 16 and 4 the Nyquist wave also cools the coldest node.
    st, ions = plasma(LIMITED; p = [1, 1 / 1024, 16, 1 / 1024], drift = 0, nfloor = 1e-6)
    ions.x[1] .= CELL .* (0:3)
    ions.weight .= CELL .* [1, 1 / 4096, 1, 1 / 4096]
    @test_throws "source decreases entropy" electron_conduction_diagnostics(init!(st, ions), ions)
    @test_throws "require a field-aligned or flux-limited" electron_conduction_diagnostics(
        plasma(IDEAL)...,
    )
end

# On a checkerboard every cell has two warmer or two colder neighbors along x and along y. With
# the field along x half of the difference of the conductivities acts across it. A cell loses the
# flux q through each of its faces, whose sizes along x and y are as four to three.
@testset "The flux vector of a hot cell is limited as a whole and warms cold cells" begin
    dt = 1 / 256
    function half(hot, cold)
        function euler(hot, cold)
            # A cold cell has no harmonic mean and takes heat at the full conductivity.
            mobility = iszero(cold) ? 1 : 4 * hot * cold / (hot + cold)^2
            classical, cap = mobility * (hot - cold), hot^1.5
            heat = dt / 2 * 14 * classical * cap / (cap + 5 * classical)
            return hot - heat, cold + heat
        end
        return ((hot, cold) .+ euler(euler(hot, cold)...)) ./ 2
    end
    closure = JointFaceFluxLimitedConductingElectrons(
        2.0;
        kappa_parallel = 1,
        kappa_perpendicular = 0.5,
        electron_mass = 1,
        alpha = 1,
    )
    for cold in (0.0, 0.5)
        # The third axis has one cell, which exchanges no heat with itself.
        g = FourierGrid((2, 2, 1), (1.0, 1.0, 1.0))
        ions = ParticleSet{3,Float64}(4; m = 2.0^60)
        load_lattice!(ions, (0.0, 0.0, 0.0), g.L, g.n)
        set_density_weight!(ions, 1, g)
        st = HybridStepper(g, HybridModel(closure; nfloor = 0.5), NGP(), 4)
        st.fields.B[1] .= 1
        st.fields.pe .= [1 cold; cold 1]
        step!(init!(st, ions), ions, dt)
        hot, warm = half(half(1.0, cold)...)
        @test close_to(st.fields.pe, [hot warm; warm hot])
        report = face_flux_conduction_diagnostics(st).last
        @test (report.maps, report.warmed_cells) == (2, iszero(cold) ? 2 : 0)
    end
end

# Light ions at the cell centers with the small velocity u*cos(x) compress the electrons, whose
# pressure is 1 + P*sin(x). The mean of two neighboring cells contains the factor cos(CELL/2).
@testset "Moving ions compress the electrons, and the pressure pushes them back" begin
    st, ions = plasma(IDEAL; c = 0, drift = 0)
    nodes, centers = CELL .* (0:3), CELL .* (0.5:3.5)
    u, P, mean = 2.0^-27, 2.0^-28, cos(CELL / 2)
    ions.m = 1
    ions.v[1] .= u .* cos.(centers)
    foreach(B -> fill!(B, 0), st.fields.B)
    st.fields.pe .+= P .* sin.(nodes)
    init!(st, ions)
    # The velocity starts at the time zero and moves on by half of each step around it.
    for (h, kick) in ((1 / 4, 1 / 8), (1 / 8, 3 / 16))
        u -= kick * mean * P
        P += h * 5 / 3 * mean * u
        step!(st, ions, h; NB = 2)
        @test close_to(st.fields.pe, 1 .+ P .* sin.(nodes))
        @test close_to(st.fields.E[1], -P .* cos.(nodes))
        @test close_to(ions.v[1], u .* cos.(centers))
    end
end

@testset "Resistive losses heat conducting electrons at any field strength" begin
    # The current of a circular field is parallel to it and has the same size everywhere.
    for (η, ηH) in ((0.02, 0), (0.02, 0.003)), κ in (0, 3), b in (0.3, 2.0^-1017)
        field, loss = (0, b .* real.(TURN), b .* imag.(TURN)), η + ηH
        st, ions = plasma(ConductingElectrons(5 / 3; κ); field, η, ηH)
        # The relative field, the mean pressure and the wave of the pressure.
        rate((a, _, c)) =
            [-(im * DRIFT + loss) * a, 2 / 3 * loss * abs2(b * a), -(im * DRIFT + 2 / 3 * κ) * c]
        y = ComplexF64[1, 1, 0.5]
        for (h, NB) in ((1 / 8, 2), (1 / 16, 1))
            step!(st, ions, h; NB)
            for _ = 1:NB
                y = runge_kutta(rate, y, h / NB)
            end
            a, p, c = y
            across = -(im * DRIFT + loss) * a .* TURN
            (; pe, E, B) = st.fields
            @test close_to(B[2] ./ b, real.(a .* TURN)) && close_to(B[3] ./ b, imag.(a .* TURN))
            @test close_to(E[2] ./ b, real.(across)) && close_to(E[3] ./ b, imag.(across))
            @test close_to(pe, real.(p .+ c .* WAVE))
        end
    end
end

@testset "A field is carried along although its product with the drift underflows" begin
    # The wavenumber is 2^300, so a step of this length moves the ions by one over it.
    small = 2.0^-550
    field = (0, 0, small .* real.(WAVE))
    for closure in (IDEAL, IsothermalElectrons(0.0))
        st, ions = plasma(closure; p = 0, drift = small, field, scale = 2.0^-300)
        step!(st, ions, 2.0^250)
        a = runge_kutta(a -> -im * a, 1, 1)
        @test close_to(st.fields.B[3] ./ small, real.(a .* WAVE))
    end
end

@testset "The face closures report the heat that crossed their faces" begin
    counts(maps; finite = maps, cold = 0, warmed = 0) = (;
        maps,
        finite_entropy_maps = finite,
        negative_entropy_maps = 0,
        unresolved_entropy_maps = 0,
        cold_to_positive_maps = cold,
        remaining_cold_maps = 0,
        warmed_cells = warmed,
    )
    counted(receipt) = receipt[keys(counts(0))]
    for (name, κ) in ((:faces, 3), (:joint_faces, 3 * (1 - 1 / 16)))
        st, ions = plasma(first(CASES[name]); c = 1 / 4, drift = 0)
        reports = map(((1 / 8, 2), (1 / 16, 1))) do (h, NB)
            old = copy(st.fields.pe)
            step!(st, ions, h; NB)
            return old, copy(st.fields.pe), face_flux_conduction_diagnostics(st)
        end
        for ((old, new, (; last, cumulative)), maps, total) in zip(reports, (4, 2), (4, 6))
            # Only the rounding of the stored pressure changes the energy.
            @test last.storage_energy == Q(CELL) / (Q(5 / 3) - 1) * (sum(Q, new) - sum(Q, old))
            lower, upper = last.finite_entropy_bounds
            entropy = 3 / 2 * CELL * sum(log.(new ./ old))
            @test lower <= upper && close_to((lower, upper), entropy)
            @test (counted(last), counted(cumulative)) == (counts(maps), counts(total))
        end
        one, two = last.(reports)
        @test (one.scope, one.time, one.step) == (:accepted_conduction_half_maps, 1 / 8, 1)
        @test (two.time, two.step) == (3 / 16, 2)
        @test one.last == one.cumulative
        for key in (:storage_energy, :finite_entropy_bounds)
            @test two.cumulative[key] == one.last[key] .+ two.last[key]
        end
        # The first map has the largest flux relative to the saturated flux of the hot side.
        fraction = heat_flux(κ, 1 / 2 / CELL, 5 / 4) / (0.3 * 5 / 4 * sqrt(4 * 5 / 4))
        @test one.last.max_cap_fraction_squared ≈ fraction^2 rtol = 64eps()
        @test two.last.max_cap_fraction_squared < two.cumulative.max_cap_fraction_squared
        @test two.cumulative.max_cap_fraction_squared == one.last.max_cap_fraction_squared
        directional = name === :faces ? nothing : :joint_directional_donor
        @test get(two, :saturation_scope, nothing) === directional
        # A wrapper of the stepper can take back an accepted step.
        before = contents(st.fields, ions, two)
        step!(st, ions, 1 / 16)
        H._restore_pressure_transaction!(st, ions)
        report = face_flux_conduction_diagnostics(st)
        @test isempty(differences(contents(st.fields, ions, report), before))
    end
    # The first map warms both cold cells, so only the second one has a finite entropy change.
    st, ions = plasma(FACES; p = [1, 1, 0, 0], drift = 0)
    step!(st, ions, 1 / 8)
    receipt = face_flux_conduction_diagnostics(st).last
    @test counted(receipt) == counts(2; finite = 1, cold = 1, warmed = 2)
end

@testset "A rejected stage or initial state brings back the whole plasma" begin
    state(st, ions) =
        contents(st.fields, st.pressure_work.Eforce, st.time, st.step, st.last_dt, ions)
    # At c = 0.74 only the sum of the four stages has a negative pressure. At c = 0.8 the
    # second stage of the second substep has one.
    for (c, NB, place) in ((0.74, 1, "(subcycle 1, stage 5)"), (0.8, 2, "(subcycle 2, stage 2)"))
        st, ions = plasma(IDEAL; c)
        before = state(st, ions)
        @test_throws place step!(st, ions, 1 / 4; NB)
        @test isempty(differences(state(st, ions), before))
    end
    fast!(st, ions) = foreach(a -> fill!(a, 1e200), (ions.v[1], st.fields.B[3]))
    next!(st, ions) = step!(st, ions, 1 / 8)
    for (message, (advance!, closure, change!)) in (
        "carried electric field must be finite" => (init!, IDEAL, fast!),
        "requires positive pressure or a wholly cold state" =>
            (init!, LIMITED, (st, _) -> st.fields.pe .= [2, 2, 0, 0]),
        "unequal conductivities require nonzero magnetic direction" =>
            (init!, first(CASES.field_aligned), (st, _) -> foreach(B -> fill!(B, 0), st.fields.B)),
        "transport scalar populations require q = 1" =>
            (init!, CONDUCTING, (_, ions) -> ions.q = 2),
        "field input must be finite" => (next!, CONDUCTING, (st, _) -> st.fields.E[1][1] = NaN),
        "transport carried ion force must be finite" =>
            (next!, CONDUCTING, (st, _) -> st.pressure_work.Eforce[1][1] = NaN),
    )
        st, ions = plasma(closure)
        change!(st, ions)
        before = state(st, ions)
        @test_throws message advance!(st, ions)
        @test isempty(differences(state(st, ions), before))
    end
end

@testset "The recommended step respects the bound of the conduction" begin
    # At this gyrofrequency the magnetic bounds are far above those of the conduction.
    recommend(closure; nfloor = 0.5, options...) =
        recommended_dt(first(plasma(closure; nfloor)); Ω_ci = 1 / 100, options...)
    magnetic(; options...) = recommended_dt(FourierGrid((4,), (2pi,)); Ω_ci = 1 / 100, options...)
    # The Nyquist wave with k^2 = 4 decays fastest, and the density is at least 1/2.
    spectral_limit = 2.785 / (2 / 3 * 3 * 4 / 0.5)
    @test recommend(CONDUCTING) ≈ 0.8 * spectral_limit rtol = 8eps()
    @test recommend(CONDUCTING; NB = 3, safety = 0.5) ≈ 3 * 0.5 * spectral_limit rtol = 8eps()
    @test recommend(CONDUCTING; NB = big(3)) === recommend(CONDUCTING; NB = 3)
    @test recommend(LIMITED) ≈ 0.8 * spectral_limit rtol = 8eps()
    # The temperature is at most 1.5/0.5 = 3, and the conductivity grows like its power 5/2.
    spitzer(kappa) = FluxLimitedConductingElectrons(
        5 / 3;
        kappa,
        LIMIT...,
        conductivity = :spitzer,
        reference_temperature = 2,
    )
    @test recommend(spitzer(3)) ≈ 0.8 * spectral_limit / (3 / 2)^2.5 rtol = 8eps()
    # An explicit step of the heat flow between cells keeps the pressure positive.
    face_limit = 0.5 * CELL^2 / (2 / 3 * 3)
    @test recommend(FACES) ≈ 0.8 * face_limit rtol = 8eps()
    @test recommend(first(CASES.joint_faces); NB = 2) ≈ 2 * 0.8 * face_limit / 8 rtol = 8eps()
    # Without conduction only the magnetic bound remains.
    for closure in (ConductingElectrons(5 / 3; κ = 0), spitzer(0), IDEAL)
        @test recommend(closure) == magnetic()
    end
    st, _ = plasma(spitzer(3); p = 0)
    @test recommended_dt(st; Ω_ci = 1 / 100) == magnetic()
    single = HybridStepper(FourierGrid((1,), (1.0,)), HybridModel(CONDUCTING), CIC(), 0)
    @test recommended_dt(single) == recommended_dt(single.g)
    # The whole bound is strict, also after the division of the step by the substeps. For five
    # substeps the quotient of the rounded product would be rounded up to the bound.
    strong = FaceFluxLimitedConductingElectrons(5 / 3; kappa = 9, LIMIT...)
    for closure in (ConductingElectrons(5 / 3; κ = 11), strong), NB in (1, 3, 5)
        st, _ = plasma(closure; nfloor = 0.5)
        fill!(st.fn, 0.5)
        dt = recommended_dt(st; NB, safety = 1, Ω_ci = 1 / 100)
        @test H._validate_conduction_substep(st, dt / NB) === nothing
        @test_throws "strict" H._validate_conduction_substep(st, nextfloat(dt / NB, 4))
    end
    # Zero stands for a step or substep below the resolution of the grid precision. The bounds
    # of the last two substeps are about 1e-330 and 1e-325.
    @test recommend(IDEAL; safety = 1e-310) == recommend(IDEAL; safety = 1e-308, NB = 2^62) == 0
    @test recommend(CONDUCTING; safety = 1e-308) == 0
    extreme = ConductingElectrons(5 / 3; κ = 1e300)
    @test recommend(extreme; nfloor = 1e-30) == 0
    @test recommend(extreme; nfloor = 1e-20, safety = 1e-5, NB = 2^62) == 0
    @test recommend(extreme; nfloor = 1e-20, safety = 1e-5, NB = big(2)^62) == 0
    @test H._conduction_dt_down(Float64, Q(1 // 10)) === prevfloat(0.1)
    @test H._conduction_dt_down(Float64, Q(1 // 3)) === 1 / 3
    @test H._conduction_dt_down(Float64, 2 * Q(floatmax())) === floatmax()
    @test H._conduction_dt_down(Float32, Inf) === floatmax(Float32)
    for bound in (NaN, -1.0, -Inf)
        @test_throws "must be nonnegative" H._conduction_dt_down(Float64, bound)
    end
end

@testset "Fields and substeps that the stages cannot use are refused" begin
    # Advance the fields of a plasma with the midpoint density one after a change.
    advance(closure, h, change! = identity; options...) = function ()
        st, _ = plasma(closure; drift = 0, options...)
        fill!(st.fn, 1)
        change!(st)
        return H._advance_hybrid_fields!(st, h, 1)
    end
    gyrotropic(h) = advance(EvolvingCGLElectrons(), h; field = (1, 0, 0))
    moving(u; options...) = advance(IDEAL, 1.0, st -> st.fui[1] .= u; options...)
    # The four stages of this field are finite, but not their sum.
    function growing!(st)
        fill!(st.fn, 2.0^1000)
        fill!(st.fui[1], 2.0^-20)
        st.fields.B[3] .= 2.0^950 .* real.(WAVE)
    end
    uniform(size) = (0, 0, size)
    waving = (0, 0, real.(WAVE))
    st, _ = plasma(LIMITED)
    check_inputs(
        "midpoint density must be finite" => advance(IDEAL, 0.1, st -> st.fn[1] = Inf),
        "midpoint ion velocity must be finite" => moving(NaN),
        "midpoint density must be finite and at least" =>
            advance(CONDUCTING, 0.1, st -> st.fn[1] = 1e-7),
        "ideal electric field must be finite" => moving(1e200; field = uniform(1e200)),
        "pressure rate must be finite" => moving(1e10 .* real.(WAVE); p = 1e300),
        "magnetic rate must be finite" =>
            moving(1e100 .* real.(WAVE); p = 0, field = uniform(1e100), scale = 1e-150),
        "magnetic stage must be finite" =>
            advance(IDEAL, 1e10, st -> st.fui[1] .= 1e155; p = 0, field = 1e147 .* waving),
        "magnetic candidate must be finite" => advance(IDEAL, 2.0^40, growing!; p = 0),
        "face conduction requires a positive resolved subcycle" => advance(FACES, 0.0),
        "face conduction subcycle violates the strict positive" => advance(FACES, 2.0),
        "active electron conduction requires a positive resolved" => advance(CONDUCTING, 0.0),
        "violates the strict pure-diffusion RK4 bound" => advance(CONDUCTING, 0.5),
        "violates the strict pure-diffusion RK4 bound" => advance(LIMITED, 0.5),
        "conduction requires the actual RK substep" =>
            () -> H._validate_conduction_stage(st, nothing, st.fields.pe, LIMITED),
        "gyrotropic RK4 requires a positive resolved substep" => gyrotropic(0.0),
        "require a face flux-limited closure" => () -> face_flux_conduction_diagnostics(st),
    )
end

@testset "Arrays with two roles are refused" begin
    weighted(ions, weight) =
        ParticleSet{1,Float64}(ions.x, ions.v, weight, ions.id, ions.tag, 1.0, 1.0)
    function share_scratch!(work)
        (; odd, rate) = work.conduction
        work.conduction = H._SpectralConductionWorkspace{1,Float64}(odd, odd, rate)
    end
    # Each function changes the stepper, its workspace or the ions and returns the ions.
    cases = (
        "evolving pressure must have independent storage" =>
            (st, _, ions) -> (st.fn = st.fields.pe; ions),
        "evolving pressure must not alias particle storage" =>
            (st, _, ions) -> weighted(ions, st.fields.pe),
        "transport force size (3,)" =>
            (_, work, ions) -> (work.Eforce = ntuple(_ -> zeros(3), 3); ions),
        "transport force arrays must have independent storage" =>
            (_, work, ions) -> (work.saved_Eforce = work.Eforce; ions),
        "transport force must have independent storage" =>
            (st, work, ions) -> (st.fn = work.Eforce[1]; ions),
        "transport force must have independent storage" =>
            (st, work, ions) -> (st.work = work.Eforce[1]; ions),
        "transport force must not alias particle storage" =>
            (_, work, ions) -> weighted(ions, work.Eforce[1]),
        "conduction scratch must have independent storage" =>
            (st, work, ions) -> (st.fn = work.conduction.odd[1]; ions),
        "conduction scratch must not alias particles" =>
            (_, work, ions) -> weighted(ions, work.conduction.nyquist[1]),
        "conduction scratch roles must be independent" =>
            (_, work, ions) -> (share_scratch!(work); ions),
    )
    for (message, change!) in cases
        st, ions = plasma(LIMITED)
        @test H._validate_pressure_storage(st, ions) === nothing
        particles = change!(st, st.pressure_work, ions)
        @test_throws message H._validate_pressure_storage(st, particles)
    end
end
