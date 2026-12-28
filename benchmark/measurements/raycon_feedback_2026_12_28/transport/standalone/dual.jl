include(joinpath(pwd(), "benchmark", "raycon_history.jl"))
BLAS.set_num_threads(1)
println((VERSION, Threads.nthreads(), BLAS.get_num_threads(), pathof(HybridPlasmaPIC)))
const Q = Rational{BigInt}
const R = H.Raycon
const hz = 1 // 8192
const dτ = (1, 1, 1, 1 // 2, 1, 1)
const probe = R.cmod_parameters()
const uc = PlasmaUnits(1e20, 1.0, probe.cnst.mp, probe.cnst.e, 4e-7 * pi, probe.cnst.c)
const ys = [2.375 2.375 3.0; 0.0 0.0 0.0; 0.0 0.0 0.0; 0.0 0.0 0.0]
const dep = [0.0 0.125 0.25; 0.0 0.125 0.375; 0.0 0.0 0.0]
const shape = (; sigma = [0.0, 1.0, 2.0], y = ys, status = :end_of_span)
const ray = (rays = [shape], amplitude = [(; shape..., dep, lnP = log.([1.0, 3 / 4, 3 / 8]))])
const gains = (times = (0, 2hz, 4hz), gains = (0, 2, 0))
const root = joinpath(ENV["RAYCON_STUDY"], "dual")
mkpath(root)
function fresh(T; electrons = true, ions = true, cold = false)
    mesh = ToroidalAnnulusGrid((3, 5, 3); R0 = 2, r_inner = 1 / 4, r_outer = 1 / 2, T)
    e =
        electrons ?
        raycon_annulus_heating(
            mesh,
            probe,
            ray;
            electron_species = 1,
            electron_power = 2,
            power_envelope = gains,
            launch_energy = cold ? 0 : 5hz,
        ) : nothing
    i =
        ions ?
        raycon_annulus_ion_heating(
            mesh,
            uc,
            probe,
            ray;
            ion_species = 2,
            population = 1,
            ion_power = 8,
            deposition_scale = 1,
            power_envelope = gains,
            launch_energy = cold ? 0 : 30hz,
        ) : nothing
    p = ParticleSet{3,T}(240; q = 1, m = 2)
    load_toroidal_annulus_cold!(p, mesh; number_density = 1, particles_per_cell = (2, 2, 2))
    beta0 = toroidal_annulus_vacuum_flux(mesh; strength = 1.0)
    st = ToroidalAnnulusHybridPIC(
        mesh,
        [p];
        beta0,
        pe0 = fill(T(1 / 8), mesh.n),
        pressure_reservoir = (1 / 8, 1 / 8),
        rf_heating = e,
        ion_rf_heating = i,
    )
    return init!(st, st.owners)
end
F(t) = hz * (t <= 2 ? t^2 / 2 : t <= 4 ? 4 - (4 - t)^2 / 2 : 4)
function verify(st, T, k)
    r = toroidal_annulus_diagnostics(st)
    t = sum(Q, dτ[1:k]; init = Q(0))
    prev = t - Q(dτ[k])
    @test r.time == t * hz
    @test r.step == k
    @test iszero(r.accounting_defect)
    @test abs(r.deposited_charge_defect) <= 64eps(T) * only(r.charge)
    e = r.rf_heating
    ee = min(F(t), 5hz / 2)
    de = ee - min(F(prev), 5hz / 2)
    @test e.cumulative_work == e.cumulative_outside_energy == ee
    @test e.last_work == e.last_outside_energy == de
    @test e.launch_reservoir.remaining_energy == 5hz - 2ee
    @test e.launch_reservoir.last_debit == 2de
    @test e.power_gain == (t <= 2 ? t : t <= 4 && ee < 5hz / 2 ? 4 - t : 0)
    i = r.ion_rf_heating
    ie = min(F(t), 30hz / 8)
    di = ie - min(F(prev), 30hz / 8)
    @test i.cumulative_partition.launched == 8ie
    @test i.cumulative_partition.mapped_absorption == ie
    @test i.cumulative_partition.outside_absorption == 2ie
    @test i.cumulative_partition.unabsorbed_residual == 5ie
    @test i.last_partition.launched == 8di
    @test i.last_partition.mapped_absorption == di
    @test i.cumulative_work.ideal + i.total_pending == ie
    @test i.launch_reservoir.remaining_energy == 30hz - 8ie
    @test i.cumulative_work.stored == i.cumulative_work.ideal + i.cumulative_work.storage_residual
    if k == 1
        # No ion kick enters an RK stage. Compare with an independent electron-only evolution.
        electron = fresh(T; ions = false)
        step!(electron, electron.owners, T(hz))
        @test st.fields.pe == electron.fields.pe
        @test st.beta == electron.beta
        @test only(st.owners).x == only(electron.owners).x
        @test st.ion_rf_phase.before == only(electron.owners).v
        p = only(st.owners)
        b = only(electron.owners)
        @test p.v != b.v
        @test p.weight == b.weight && p.id == b.id
        work = sum(
            Q(p.m) * Q(p.weight[j]) * (Q(p.v[d][j])^2 - Q(b.v[d][j])^2) / 2 for j = 1:240, d = 1:3
        )
        @test work == i.last_work.stored > 0
        impulse = ntuple(
            d -> sum(Q(p.m) * Q(p.weight[j]) * (Q(p.v[d][j]) - Q(b.v[d][j])) for j = 1:240),
            3,
        )
        @test impulse == i.last_work.cartesian_momentum_residual
        # At equilibrium pressure changes by the RF rate with only a small
        # compression correction. The stationary first segment heats the
        # middle radial ring at the outboard midplane in all three sectors.
        V = (2pi)^2 * (2 + 3 / 8) * (3 / 8) * (1 / 8) / 15
        delta = st.fields.pe[2, 1, 1] - 1 / 8
        target = (2 / 3) * Float64(ee) / (3V)
        error = abs(delta / target - 1)
        @test error < (T == Float64 ? 0.001 : 0.005)
        println((;
            T,
            pressure_error = error,
            ion_energy = Float64(work),
            ion_ideal = Float64(i.last_work.ideal),
            momentum = Float64.(impulse),
        ))
    end
end
function advance(st, T, k)
    sample = @timed step!(st, st.owners, T(dτ[k] * hz))
    println((; T, k, seconds = sample.time, bytes = sample.bytes, peak = Sys.maxrss()))
    verify(st, T, k)
end
function paths(T)
    return ntuple(i -> joinpath(root, string(T) * ("-mid.raw", "-mid.arc", "-last.raw")[i]), 3)
end
function savecase(T)
    raw, arc, finished = paths(T)
    st = fresh(T)
    init = H._checkpoint_state(st)
    step!(st, st.owners, 0)
    @test agrees(H._checkpoint_state(st), init)
    for k in eachindex(dτ)
        advance(st, T, k)
        if k == 2
            save_checkpoint(raw, st)
            archive_run(arc, st)
            expected = deserialize(raw)
            @test agrees(load_run(arc).state, expected)
            before = read(raw)
            @test_throws ArgumentError step!(st, st.owners, T(-hz))
            @test agrees(H._checkpoint_state(st), expected)
            step!(st, st.owners, 0)
            @test agrees(H._checkpoint_state(st), expected)
            st.ion_rf_phase.pending[1] += 1
            @test_throws ArgumentError save_checkpoint(raw, st)
            @test read(raw) == before
            st.ion_rf_phase.pending[1] -= 1
            @test agrees(H._checkpoint_state(st), expected)
        end
    end
    save_checkpoint(finished, st)
    unheated = fresh(T; electrons = false, ions = false)
    disabled = fresh(T; cold = true)
    for x in (unheated, disabled)
        step!(x, x.owners, T(hz))
    end
    @test agrees(disabled.fields, unheated.fields)
    @test agrees(disabled.owners, unheated.owners)
    @test agrees(disabled.beta, unheated.beta)
end
function readcase(T)
    raw, arc, finished = paths(T)
    mid = deserialize(raw)
    final = deserialize(finished)
    for (reader, file) in ((load_checkpoint!, raw), (load_archive!, arc))
        st = fresh(T)
        reader(st, file)
        @test agrees(H._checkpoint_state(st), mid)
        for k = 3:6
            advance(st, T, k)
        end
        @test agrees(H._checkpoint_state(st), final)
        bad = deepcopy(mid)
        bad.ion_rf_phase.pending[1] += 1
        path = joinpath(root, "tampered.raw")
        serialize(path, bad)
        @test_throws ArgumentError load_checkpoint!(st, path)
        @test agrees(H._checkpoint_state(st), final)
    end
end
@testset "Two prescribed budgets and their synchronous endpoints" begin
    for T in (Float64, Float32)
        if first(ARGS) == "write"
            savecase(T)
        else
            readcase(T)
        end
    end
end
