using HybridPlasmaPIC, Test, Serialization, LinearAlgebra
const H = HybridPlasmaPIC
const R = H.Raycon
const Q = Rational{BigInt}
const p = R.cmod_parameters()
const units = PlasmaUnits(1e20, 7.9, p.cnst.mp, p.cnst.e, 4e-7 * pi, p.cnst.c)
# Straight line R = 1+2t on the midplane crosses both walls twice.
# Electron absorption is t/4, deuterium t²/4. The illuminated
# intervals are [1/4,3/8] and [5/8,3/4], length and first moment
# fixed by symmetry, independent of the adaptive sample partition.
const t = [0.0, 0.25, 0.625, 1.0]
const y = [(1 .+ 2t)'; zeros(3, 4)]
const dep = [t'; (t .^ 2)'; (t ./ 2)'] ./ 4
const supplied = (;
    rays = [(; status = :end_of_span)],
    amplitude = [(; sigma = t, y, dep, status = :end_of_span)],
)
const dt = 1 / 1024
const schedule = (times = (0.0, dt / 2, 3dt, 4dt), gains = (0.0, 2.0, 2.0, 0.0))
const profile = (electron_species = 1, electron_power = 3 / 8, deposition = :resolved)
const receiver = (
    ion_species = 2,
    population = 1,
    ion_power = 1 / 4,
    deposition_scale = 2,
    deposition = :resolved,
)
function prepare(T; electron = true, ion = true, flat = false, inactive = false)
    mesh = ToroidalAnnulusGrid(
        (3, 5, 3);
        R0 = 2,
        r_inner = 1 / 4,
        r_outer = 1 / 2,
        elongation = 1.25,
        T,
    )
    eargs =
        flat ? (; electron_power = 9 / 16) :
        (; power_envelope = schedule, launch_energy = inactive ? 0.0 : 15dt / 16)
    rf_heating =
        electron ? raycon_annulus_heating(mesh, p, supplied; profile..., eargs...) : nothing
    ion_rf_heating =
        ion ?
        raycon_annulus_ion_heating(
            mesh,
            units,
            p,
            supplied;
            receiver...,
            launch_energy = inactive ? 0.0 : 3dt / 16,
        ) : nothing
    markers = ParticleSet{3,T}(240; q = 1, m = 2)
    load_toroidal_annulus_cold!(
        markers,
        mesh;
        number_density = T(1),
        particles_per_cell = (2, 2, 2),
    )
    beta0 = toroidal_annulus_vacuum_flux(mesh; strength = T(1))
    plasma = (; beta0, pe0 = fill(T(1 / 8), mesh.n), pressure_reservoir = (T(1 / 8), T(1 / 8)))
    st = ToroidalAnnulusHybridPIC(mesh, [markers]; plasma..., rf_heating, ion_rf_heating)
    return init!(st, st.owners)
end
function equal_state(@nospecialize(a), @nospecialize(b))
    a === b && return true
    typeof(a) === typeof(b) || return false
    a isa AbstractArray &&
        return axes(a) == axes(b) && all(i -> equal_state(a[i], b[i]), eachindex(a, b))
    (a isa Union{Number,Symbol,Type,AbstractString} || isbitstype(typeof(a))) &&
        return isequal(a, b)
    return all(i -> equal_state(getfield(a, i), getfield(b, i)), 1:nfields(a))
end
function proceed(st)
    step!(st, st.owners, dt)
    return toroidal_annulus_diagnostics(st)
end
function totals(st)
    a = only(st.owners)
    w = Q.(a.weight)
    mv = map(v -> Q(a.m) .* w .* Q.(v), a.v)
    energy = sum(sum(u .* Q.(v)) for (u, v) in zip(mv, a.v)) / 2
    return energy, map(sum, mv), sum(w .* Q(a.q))
end
function assert_budget(st, k)
    d = toroidal_annulus_diagnostics(st)
    e, i = d.rf_heating, d.ion_rf_heating
    # Exact effective launch duration for each channel.
    D = Q(dt) * (k == 0 ? 0 // 1 : k == 1 ? 3 // 2 : 5 // 2)
    E = Q(dt) * (k == 0 ? 0 // 1 : 3 // 4)
    @test e.cumulative_exposure == D
    @test i.cumulative_exposure == E
    # Both outgoing cuts fall 1/3 along a chord of width 3/8.
    # With 96 significant bits, rounding 1/3 gives (2^97+1)/(3*2^97),
    # displacing each right endpoint by 2^-100 in the global variable.
    q = Q(BigFloat(1 // 3; precision = 96))
    shift = (q - 1 // 3) * 3 / 8
    @test shift == 1 // big(2)^100
    e_inside = (1 // 4 + 2shift) * 3 / 8
    ion_inside = ((3 // 8 + shift)^2 - (1 // 4)^2 + (3 // 4 + shift)^2 - (5 // 8)^2) / 8
    @test e.annulus_power == e_inside && e.outside_power == 3 // 8 - e_inside
    @test e.cumulative_work == D * e_inside &&
          e.cumulative_outside_energy == D * (3 // 8 - e_inside)
    @test e.launch_reservoir.remaining_energy == 15Q(dt) / 16 - 3D / 8
    @test i.launch_reservoir.remaining_energy == 3Q(dt) / 16 - E / 4
    b = i.cumulative_partition
    @test b.mapped_absorption == E * ion_inside
    @test b.outside_absorption == E * (1 // 8 - ion_inside)
    @test b.unabsorbed_residual == E / 8
    @test b.launched == E / 4
    @test i.total_pending + i.cumulative_work.ideal == E * ion_inside
    @test i.cumulative_work.ideal + i.cumulative_work.storage_residual == i.cumulative_work.stored
    @test d.energy.total - d.initial_energy ==
          d.cumulative_controller_work +
          e.cumulative_stage_defect +
          d.cumulative_rk_defect +
          e.cumulative_work +
          i.cumulative_work.stored
    @test iszero(d.accounting_defect)
end
function independent(T)
    st, eonly, flat, idle, dark = prepare(T),
    prepare(T; ion = false),
    prepare(T; flat = true),
    prepare(T; inactive = true),
    prepare(T; electron = false, ion = false)
    assert_budget(st, 0)
    charge = last(totals(st))
    di = map(proceed, (st, eonly, flat, idle, dark))
    E1, P1, q1 = totals(st)
    E0, P0, q0 = totals(eonly)
    kick = di[1].ion_rf_heating.last_work
    @test E1 - E0 == kick.stored > 0
    @test map(-, P1, P0) == kick.cartesian_momentum_residual
    @test charge == q1 == q0
    @test st.beta == eonly.beta && st.fields.pe == eonly.fields.pe
    @test first(st.owners).x == first(eonly.owners).x
    @test first(st.owners).v != first(eonly.owners).v
    @test st.beta == flat.beta && st.fields == flat.fields
    @test equal_state(first(st.owners), first(flat.owners))
    @test idle.beta == dark.beta && idle.fields == dark.fields
    @test equal_state(first(idle.owners), first(dark.owners))
    @test st.fields.pe != dark.fields.pe
    assert_budget(st, 1)
    println((;
        T,
        kick = Float64(kick.ideal),
        residual = Float64(kick.storage_residual),
        momentum = Float64.(kick.cartesian_momentum_residual),
    ))
    return st
end
function run(stage)
    println((;
        Julia = VERSION,
        threads = Threads.nthreads(),
        blas = BLAS.get_num_threads(),
        pkg = pathof(H),
    ))
    @testset "A177 two channels $T" for T in (Float32, Float64)
        file = joinpath(ARGS[2], "both-$T")
        if stage == "write"
            st = independent(T)
            save_checkpoint(file * ".raw", st)
            archive_run(file * ".arc", st)
            for k = 2:4
                proceed(st)
                assert_budget(st, k)
            end
            serialize(file * ".end", H._checkpoint_state(st))
        else
            expected = deserialize(file * ".end")
            for (load!, suffix) in ((load_checkpoint!, ".raw"), (load_archive!, ".arc"))
                st = prepare(T)
                load!(st, file * suffix)
                assert_budget(st, 1)
                for k = 2:4
                    proceed(st)
                    assert_budget(st, k)
                end
                @test equal_state(H._checkpoint_state(st), expected)
            end
        end
    end
    println((; peak_bytes = Sys.maxrss()))
end
run(ARGS[1])
