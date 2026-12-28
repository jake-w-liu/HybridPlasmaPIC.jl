include("oracle.jl")
function momentum(before, after, m)
    ntuple(c -> sum(m .* (Q.(after[c]) .- Q.(before[c]))), 3)
end
function dke(before, after, m)
    sum(sum(m .* (Q.(after[c]) .^ 2 .- Q.(before[c]) .^ 2)) for c = 1:3) / 2
end
@testset "RF heating, cancellation, signed underflow, pending work" begin
    for T in (Float32, Float64),
        cold in (true, false),
        sign in (-1, 1),
        k in (12, 70, 121, 149, 150, 300, 1000, 1074, 1080, 2000),
        offset in (-1, 0, 1)

        p = ParticleSet{3,T}(2; q = 1, m = 1)
        p.weight .= 1
        p.v[3] .= sign .* (1, cold ? 1 : 3)
        v = map(copy, p.v)
        W = Q(cold ? 1 : 3) + offset * pow2(-k)
        work = H._tah_ion_rf_deposit!(p, [1, 2], W, Q(1), v)
        @test work.ideal == W
        @test work.stored == dke(v, p.v, Q.(p.weight))
        @test work.momentum == momentum(v, p.v, Q.(p.weight))
        @test v[1:2] == p.v[1:2]
        for i = 1:2
            center = Q(sign * (cold ? 1 : 2))
            dev = Q(cold ? (i == 1 ? 1 : -1) : (i == 1 ? -sign : sign))
            den = inv(cold ? W : 1 + W)
            @test check_point(T, center, dev, den, p.v[3][i])
        end
    end
    for T in (Float32, Float64)
        p = ParticleSet{3,T}(2; q = 1, m = 1)
        p.weight .= 1
        p.v[3] .= 1
        v = map(copy, p.v)
        work = H._tah_ion_rf_deposit!(p, [1, 2], pow2(-2500), Q(1), v)
        @test work.ideal == work.stored == 0 && all(iszero, work.momentum)
        @test isequal(v, p.v)
    end
end

# One populated cell, complete relaxation. The bulk and dissipated
# heat follow directly from the opening center of mass.
@testset "Electron ion cell heat, pivot order, zero weight, and exact budgets" begin
    for T in (Float32, Float64),
        cold in (true, false),
        f in (Q(3, 8), Q(1)),
        e in (T === Float32 ? (-120, -69, 0, 45) : (-1060, -560, 0, 470))

        grid = FourierGrid((4,), (one(T),))
        p = ParticleSet{1,T}(4; q = 1, m = 2)
        p.id .= 1:4
        p.weight .= (0, 2, 2, 1)
        p.x[1] .= T(1 / 8)
        s = ldexp(one(T), e)
        for c = 1:3
            p.v[c] .= (T(17), c * s, (cold ? c : -2c) * s, c * s)
        end
        before = map(copy, p.v)
        ue = Q.((-3s, s, 2s))
        me = Q(3)
        m = 2 .* Q.(p.weight)
        mi = sum(m)
        ui = map(v -> sum(m .* Q.(v)) / mi, p.v)
        common = (me .* ue .+ mi .* ui) ./ (me + mi)
        drift = ui .- ue
        loss = me * mi / (me + mi) * sum(abs2, drift) / 2
        thermal = sum(sum(m .* (Q.(p.v[c]) .- ui[c]) .^ 2) for c = 1:3) / 2
        @test (thermal == 0) == cold
        source = ElectronIonCellDrag(
            grid,
            [p];
            mass = fill(T(me), 4),
            velocity = map(x -> fill(T(x), 4), ue),
            thermal_energy = zeros(T, 4),
            dt = 1,
            relaxation_rates = (4096,),
            ion_heat_fraction = T(f),
        )
        step!(source, [p])
        report = electron_cell_drag_diagnostics(source)
        @test report.last == report.cumulative
        row = report.last
        @test row.ion_heating == f * loss &&
              row.electron_heating == (1 - f) * loss &&
              row.drift_heating == loss
        @test map(first, p.v) == (T(17), T(17), T(17))
        for i = 2:4, c = 1:3
            r = m[2] / mi
            seed = cold ? (Int(i == 2) - r) * drift[c] : Q(before[c][i]) - ui[c]
            den =
                cold ? mi * r * (1 - r) * sum(abs2, drift) / (2 * f * loss) :
                thermal / (thermal + f * loss)
            @test check_point(T, common[c], seed, den, p.v[c][i])
        end
        after_ue = map(v -> Q(v[1]), source.velocity)
        heat = Q(source.thermal_energy[1])
        @test row.momentum_defect == momentum(before, p.v, m) .+ me .* (after_ue .- ue)
        @test row.thermal_rounding == heat - (1 - f) * loss
        @test row.energy_defect ==
              dke(before, p.v, m) + me * (sum(abs2, after_ue) - sum(abs2, ue)) / 2 + heat
        @test all(iszero, source.thermal_energy[2:end])
        @test all(c -> all(==(T(ue[c])), source.velocity[c][2:end]), 1:3)
    end
end

function thermal_samples(T, key, mass, temperature)
    seed = foldl(key; init = UInt64(47)) do seed, address
        x = xor(seed + 0x9e3779b97f4a7c15, UInt64(address))
        x = xor(x, x >> 30) * 0xbf58476d1ce4e5b9
        x = xor(x, x >> 27) * 0x94d049bb133111eb
        xor(x, x >> 31)
    end
    r = Xoshiro(seed)
    draw = (Float64(rand(r, UInt64) >> 12) + 0.5) * 0x1p-52
    f = Q(-2log(draw))
    a, b = Q(randn(r)), Q(randn(r))
    variance = Q(temperature) / Q(mass)
    ideal = variance * (f + a * a + b * b) / 2
    lane = setprecision(BigFloat, 512) do
        scale = sqrt(BigFloat(variance))
        Q.(T.((sqrt(BigFloat(variance * f)), scale * BigFloat(a), scale * BigFloat(b))))
    end
    return lane, ideal
end
@testset "Elliptic annulus, rotating diffuse thermal walls" begin
    for T in (Float32, Float64), face = 1:2, spin in (-0.25, 0.0, 0.125), id in (1, 137, 32771)
        R0 = Q(3)
        kappa = Q(3, 2)
        r = face == 1 ? Q(1, 2) : Q(1)
        cosphi, sinphi = Q(3, 5), Q(4, 5)
        radial, lateral = Q(3, 5) * r, Q(4, 5) * r
        R = R0 + radial
        p = (R * cosphi, R * sinphi, lateral * kappa)
        sign = face == 1 ? 1 : -1
        v = (Q(0), Q(0), Q(-sign))
        h = Q(1, 64)
        start = p .- h .* v
        normal = sign .* (radial * cosphi, radial * sinphi, lateral / kappa)
        toroidal = (-sinphi, cosphi, Q(0))
        tangent = sign .* (lateral * cosphi / kappa, lateral * sinphi / kappa, -radial)
        n2 = sum(abs2, normal)
        temp = T(1 / 8)
        mesh = ToroidalAnnulusGrid(
            (3, 3, 3);
            R0 = 3.0,
            r_inner = 0.5,
            r_outer = 1.0,
            elongation = 1.5,
            T,
        )
        law = H._tah_thermal_wall(T, (temp, temp), 47, (spin, spin))
        mass = Q(3)
        flight = H._TAHThermalFlight(law, mass, 5, 1, 2, UInt64(id))
        result = H._tah_run_wall_drift(mesh, start, v, h, 1, flight)
        event = only(result.events)
        @test event.contact.position == p && event.contact.face == face && event.contact.time == h
        lanes, ideal = thermal_samples(T, (0x7461685f74686572, 5, 1, 2, id, 1, face), mass, temp)
        vn, vphi, vpol = lanes
        shift = Q(spin) .* (-p[2], p[1], Q(0))
        out = result.velocity
        for c = 1:3
            @test check_point(
                T,
                shift[c] + vphi * toroidal[c],
                vn * normal[c] + vpol * tangent[c],
                n2,
                out[c],
            )
        end
        stored = Q.(out)
        @test sum(stored .* normal) > 0
        @test result.specific_wall_impulse == v .- stored
        @test result.specific_wall_heat == sum(abs2, v .- shift) / 2 - ideal
        @test result.specific_velocity_rounding_work == sum(abs2, stored .- shift) / 2 - ideal
        mech = sum(shift .* (stored .- v))
        @test mech - result.specific_wall_heat + result.specific_velocity_rounding_work ==
              (sum(abs2, stored) - sum(abs2, v)) / 2
        @test H._tah_run_wall_drift(mesh, start, v, h, 1, flight).velocity === out
    end
end

function capture(::Type{T}, v, c, m, w, dw = Q(0)) where {T}
    ev = H._YeeEMCaptureEvent(
        1,
        UInt64(7),
        UInt32(8),
        -one(T),
        T(m),
        T(w),
        T.(v),
        v[1] > 0 ? 2 : 1,
        dw,
        Q(0),
        Q(0),
    )
    return H._ye_capture_physics((; relativistic = true, c = T(c)), ev)
end
@testset "Relativistic capture uses physical gamma and cancels rest energy" begin
    for T in (Float32, Float64)
        u = nextfloat(zero(T))
        low, hi = T === Float32 ? (-60, 60) : (-490, 490)
        cases = (
            ((-u, zero(T), u), one(T), one(T), one(T)),
            ((prevfloat(one(T)), zero(T), zero(T)), one(T), T(3), T(0.5)),
            ((ldexp(one(T), low), zero(T), zero(T)), ldexp(one(T), hi), T(3), one(T)),
            ((T(1), T(-0.25), T(0.125)), ldexp(one(T), hi), T(3), T(0.5)),
            ((T(-3), T(1), T(2)), T(5), T(0.25), T(3)),
            ((T(3), zero(T), zero(T)), T(5), T(1), T(1)),
        )
        for (v, c, m, w) in cases
            receipt = capture(T, v, c, m, w)
            v2 = sum(x -> Q(x)^2, v)
            gap = 1 - v2 / Q(c)^2
            kinetic, impulse = setprecision(BigFloat, 3800) do
                r = sqrt(BigFloat(gap))
                mass = BigFloat(Q(m) * Q(w))
                # Rationalized kinetic energy, independent of subtracting two rest energies.
                (
                    Q(T(mass * BigFloat(v2) / (r * (1 + r)))),
                    map(x -> Q(T(mass * BigFloat(x) / r)), v),
                )
            end
            @test receipt.kinetic == kinetic
            @test receipt.impulse == impulse
            @test receipt.charge == -Q(w)
        end
        @test capture(T, (3, 0, 0), 5, 1, 1, -Q(25, 4)).kinetic == Q(25, 4)
        @test_throws "extract physical wall energy" capture(
            T,
            (3, 0, 0),
            5,
            1,
            1,
            -Q(25, 4) - pow2(-500),
        )
        @test_throws "subluminal" capture(T, (3, 4, 0), 5, 1, 1)
        @test_throws "materialized range" capture(T, (3, 0, 0), 5, floatmax(T), 1)
    end
end
println("Peak working set bytes from Sys.maxrss() = ", Sys.maxrss())
