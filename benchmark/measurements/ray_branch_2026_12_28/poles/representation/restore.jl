using HybridPlasmaPIC, HybridPlasmaPIC.Raycon, LinearAlgebra, Test, Serialization
BLAS.set_num_threads(1)
const H = HybridPlasmaPIC
const R = HybridPlasmaPIC.Raycon
const Q = Rational{BigInt}
@show VERSION pathof(H) Threads.nthreads() BLAS.get_num_threads()
flush(stdout)
const c = RayconConstants()
u(mi = 1.67262192369e-27; n = 1e20, B = 1.0) = PlasmaUnits(n, B, mi, c.e, 4e-7 * pi, c.c)
function constructor(units; model = :cld2x2, amass = [1 / 1836, 2.0, 3.0], mix = false)
    di = inertial_length(units)
    te = units.mi * alfven_speed(units)^2 / (1000units.e)
    R.RayconProblem(
        units;
        r0 = 0.67 / di,
        b0 = 7.9 / units.B0,
        iaspr = 0.22 / 0.67,
        q0 = 2,
        elong = 1.6,
        amass,
        acharge = [-1.0, 1.0, 2.0],
        n0 = 1e20 ./ units.n0 .* (mix ? [1.0, 0.5, 0.25] : [1.0, 0.52, 0.24]),
        na = mix ? fill(0.9, 3) : [1.0, 0.7, 0.7],
        nb = fill(mix ? 1.0 : 3.0, 3),
        t0 = fill(3 / te, 3),
        ta = fill(mix ? 0.9 : 1.0, 3),
        tb = ones(3),
        omega = 2pi * 80e6 / gyrofrequency(units),
        kphi = -10di,
        model,
        cnst = c,
    )
end
function prior_problem(
    units::PlasmaUnits;
    r0::Real,
    iaspr::Real,
    elong::Real,
    q0::Real,
    b0::Real = 1.0,
    amass::AbstractVector{<:Real},
    acharge::AbstractVector{<:Real},
    n0::AbstractVector{<:Real},
    na::AbstractVector{<:Real},
    nb::AbstractVector{<:Real},
    t0::AbstractVector{<:Real},
    ta::AbstractVector{<:Real},
    tb::AbstractVector{<:Real},
    omega::Real,
    kphi::Real,
    model::Symbol = :cld2x2,
    cnst::Union{Nothing,RayconConstants} = nothing,
)
    di = inertial_length(units)
    Ωci = gyrofrequency(units)
    vA = alfven_speed(units)
    cnstv =
        cnst === nothing ?
        RayconConstants(units.c, units.e, units.mi, 1 / (units.mu0 * units.c^2)) : cnst
    (isfinite(omega) && omega > 0) ||
        throw(ArgumentError("omega must be finite and positive [Ω_ci]"))
    temp_scale = units.mi * vA^2 / (units.e * 1000)   # m_i·v_A² [J] → [keV]
    # Species masses here are in units.mi. An explicit set of constants
    # can use a different mass unit in the SI engine.
    masses = collect(amass)
    if cnst !== nothing && cnstv.mp != units.mi
        isfinite(cnstv.mp) && cnstv.mp > 0 ||
            throw(ArgumentError("the Raycon reference mass must be finite and positive"))
        masses = masses .* (units.mi / cnstv.mp)
    end
    eq = SolovevEquilibrium(;
        b0 = b0 * units.B0,
        r0 = r0 * di,
        q0 = q0,
        iaspr = iaspr,
        elong = elong,
    )
    return RayconProblem(;
        eq,
        amass = masses,
        acharge = collect(acharge),
        n0 = collect(n0) .* units.n0,
        na = collect(na),
        nb = collect(nb),
        t0 = collect(t0) .* temp_scale,
        ta = collect(ta),
        tb = collect(tb),
        freq = omega * Ωci / (2π),
        kphi = kphi / di,
        model,
        cnst = cnstv,
    )
end

function oldconstructor(units; model = :cld2x2, amass = [1 / 1836, 2.0, 3.0], mix = false)
    di = inertial_length(units)
    te = units.mi * alfven_speed(units)^2 / (1000units.e)
    prior_problem(
        units;
        r0 = 0.67 / di,
        b0 = 7.9 / units.B0,
        iaspr = 0.22 / 0.67,
        q0 = 2,
        elong = 1.6,
        amass,
        acharge = [-1.0, 1.0, 2.0],
        n0 = 1e20 ./ units.n0 .* (mix ? [1.0, 0.5, 0.25] : [1.0, 0.52, 0.24]),
        na = mix ? fill(0.9, 3) : [1.0, 0.7, 0.7],
        nb = fill(mix ? 1.0 : 3.0, 3),
        t0 = fill(3 / te, 3),
        ta = fill(mix ? 0.9 : 1.0, 3),
        tb = ones(3),
        omega = 2pi * 80e6 / gyrofrequency(units),
        kphi = -10di,
        model,
        cnst = c,
    )
end
function same(x, y)
    typeof(x) === typeof(y) || return false
    x === y && return true
    if x isa AbstractArray
        return axes(x) == axes(y) && all(i -> same(x[i], y[i]), eachindex(x, y))
    end
    if x isa Union{Number,Symbol,Type,AbstractString} || isbitstype(typeof(x))
        return isequal(x, y)
    end
    all(i -> same(getfield(x, i), getfield(y, i)), 1:nfields(x))
end
function jointcase(T, dep, problem)
    units = u()
    di = inertial_length(units)

    mesh = ToroidalAnnulusGrid(
        (3, 5, 3);
        R0 = 0.67 / di,
        r_inner = 0.04 / di,
        r_outer = 0.14 / di,
        elongation = 1.6,
        T,
    )
    dt = T(1 / 1024)
    envelope = (times = (0, dt, 2dt, 4dt), gains = (0, 2, 1, 0))
    surface = (flux_surfaces = (0.4,), blend_span = (0.1, 0.7), poloidal_samples = 64)
    targets = (2 => 1, 3 => 2)
    launch = (;
        s = 0.4,
        theta = 0.001,
        kr = -31.5di,
        kz = 0.0,
        sigma_span = 0.001,
        max_conversions = 0,
        power_envelope = envelope,
        launch_energy = 3dt / 8,
        deposition = dep,
    )
    eheat = raycon_annulus_heating(
        mesh,
        units,
        problem;
        launch...,
        electron_species = 1,
        electron_power = 1 / 4,
        feedback = (; surface..., deposition_scale = 0.5),
    )
    iheat = raycon_annulus_ion_heating(
        mesh,
        units,
        problem,
        targets;
        launch...,
        ion_power = 1 / 4,
        deposition_scale = 0.5,
        feedback = (; surface..., ion_populations = targets),
    )
    @test getproperty.(iheat.receivers, :mass) == T[1.5, 3.0]
    beta0 = toroidal_annulus_vacuum_flux(mesh; strength = 1.0)
    Te = 3 * 0.856 * 1000 * units.e * units.mu0 * units.n0 / units.B0^2
    pe = T(Te * 0.856)
    function make(mass = 3.0)
        ions = map(((1.0, 1.5, 0.428), (2.0, mass, 0.214))) do (q, m, n)
            p = ParticleSet{3,T}(120; q, m)
            load_toroidal_annulus_cold!(p, mesh; number_density = n, particles_per_cell = (2, 1, 2))
            signs = (-1) .^ floor.(Int, 2 .* p.x[3] ./ mesh.dx[3])
            for v in p.v
                v .= sqrt(T(Te / m)) .* signs
            end
            p
        end
        pops = collect(ions)
        st = ToroidalAnnulusHybridPIC(
            mesh,
            pops;
            beta0,
            pe0 = fill(pe, mesh.n),
            pressure_reservoir = (pe, pe),
            rf_heating = eheat,
            ion_rf_heating = iheat,
        )
        init!(st, pops)
        return st, pops
    end

    return make()
end
function restart_old(T, dep)
    unit = u()
    mi = [1 / 1836, 1.5, 3.0]
    old = oldconstructor(unit; amass = mi, mix = true)
    new = constructor(unit; amass = mi, mix = true)
    @test old.amass != new.amass
    @show old.amass new.amass
    old_record = H._tah_rf_ray_record(old)
    saved = H._tah_rf_ray_problem(old_record)
    @test saved.amass == old.amass
    dt = T(1 / 1024)
    run = jointcase(T, dep, old)
    step!(run..., dt)
    mktempdir() do dir
        raw = joinpath(dir, "rf.raw")
        arc = joinpath(dir, "rf.arc")
        save_checkpoint(raw, run...)
        archive_run(arc, run...)
        other = jointcase(T, dep, new)
        @test_throws ArgumentError load_checkpoint!(other..., raw)
        @test_throws ArgumentError load_archive!(other..., arc)
        b = jointcase(T, dep, saved)
        d = jointcase(T, dep, saved)
        load_checkpoint!(b..., raw)
        load_archive!(d..., arc)
        @test same(H._checkpoint_state(run...), H._checkpoint_state(b...))
        @test same(H._checkpoint_state(run...), H._checkpoint_state(d...))
        step!(run..., dt)
        for branch in (b, d)
            step!(branch..., dt)
            @test same(H._checkpoint_state(run...), H._checkpoint_state(branch...))
        end
    end
end
@testset "Historical SI restoration" begin
    restart_old(Float32, :resolved)
end
