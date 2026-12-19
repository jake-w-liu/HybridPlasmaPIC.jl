module TestElectronTransferModels
using HybridPlasmaPIC, Test

@testset "Cell drag relaxes one drift exactly and shares its heat" begin
    # Two ions of total mass one meet electrons of mass 1/2 in the first cell. The
    # second cell holds no ions.
    function build()
        local ps, source
        ps = ParticleSet{1,Float64}(2)
        ps.x[1] .= (1 / 8, 1 / 4)
        ps.weight .= (1 / 4, 3 / 4)
        ps.v[1] .= (1, -1 / 2)
        ps.v[2] .= (1 / 2, 1 / 4)
        options = (mass = [0.5, 1.25], thermal_energy = [0.375, 0.75], ion_heat_fraction = 3 / 8)
        velocity = ([-0.25, 0.5], [0.5, 0.25], [0.125, -0.5])
        grid, rates = FourierGrid((2,), (1.0,)), (1.0,)
        source = ElectronIonCellDrag(
            grid,
            [ps];
            options...,
            velocity,
            dt = 1 / 2,
            relaxation_rates = rates,
        )
        return source, [ps]
    end
    mean(ps) = [sum(ps.weight .* v) for v in ps.v]
    spread(ps) = sum(sum(ps.weight .* (v .- u) .^ 2) for (u, v) in zip(mean(ps), ps.v)) / 2
    source, species = build()
    ps, Me = only(species), 1 / 2
    ion, electron, thermal = mean(ps), first.(source.velocity), spread(ps)
    step!(source, species)

    centre, decay = (ion .+ Me .* collect(electron)) ./ (1 + Me), exp(-1 / 2)
    drift = ion .- electron
    heat = Me / (1 + Me) / 2 * sum(abs2, drift) * (1 - decay^2)
    @test mean(ps) ≈ centre .+ Me / (1 + Me) * decay .* drift atol = 16eps()
    @test collect(first.(source.velocity)) ≈ centre .- decay / (1 + Me) .* drift atol = 16eps()
    @test spread(ps) ≈ thermal + 3 / 8 * heat atol = 16eps()
    @test source.thermal_energy ≈ [0.375 + 5 / 8 * heat, 0.75] atol = 16eps()
    @test last.(source.velocity) == (0.5, 0.25, -0.5)
    report = electron_cell_drag_diagnostics(source).last
    @test Float64(report.drift_heating) ≈ heat atol = 16eps()
    @test abs(report.energy_defect) <= 16eps() && maximum(abs, report.momentum_defect) <= 16eps()

    restored, particles = build()
    mktempdir() do dir
        save_checkpoint(joinpath(dir, "raw"), source, species)
        load_checkpoint!(restored, particles, joinpath(dir, "raw"))
    end
    step!(source, species)
    step!(restored, particles)
    @test only(particles).v == ps.v && restored.velocity == source.velocity
    @test restored.thermal_energy == source.thermal_energy
end

@testset "A uniform electron pressure tensor turns and relaxes at its set rates" begin
    charge, mass, field, rate, steps = -1.0, 1 / 2, 1 / 2, 1 / 2, 32
    Pxx, Pyy, Pzz, Pxy = 2.0, 1.2, 0.7, 0.3
    grid = YeeGrid((2,), (4.0,); boundaries = (:periodic,))
    fluid(; kwargs...) = YeeColdElectronFluid(
        grid;
        ion_charge = ones(2),
        electron_mass = mass,
        electron_charge = charge,
        kwargs...,
    )
    model = fluid(; ten_moment = true, electron_isotropization_rate = rate)
    fill!(model.density, 1)
    pressure = yee_electron_pressure_tensor(model)
    foreach(fill!, pressure, (Pxx, Pyy, Pzz, Pxy, 0, 0))
    fill!(model.fields.B[3], field)
    init!(model)
    foreach(_ -> step!(model, 1 / steps), 1:steps)

    # With B along z, (Pxx - Pyy) + 2i*Pxy turns at -2qB/m and the traceless part
    # decays at the set rate. Reversing the turn would change Pxy by 0.44.
    trace = Pxx + Pyy + Pzz
    plane = complex(Pxx - Pyy, 2Pxy) * exp(complex(-rate, -2 * charge * field / mass))
    along = trace / 3 + (Pzz - trace / 3) * exp(-rate)
    across = trace - along
    diagonal = ((across + real(plane)) / 2, (across - real(plane)) / 2, along)
    expected = (diagonal..., imag(plane) / 2, 0, 0)
    # Second-order half kicks leave an error near 5e-5 at this step.
    for (store, value) in zip(pressure, expected)
        @test maximum(abs, store .- value) <= 2e-4
    end
    @test sum(first, pressure[1:3]) ≈ trace
    @test all(p -> all(iszero, p), model.momentum)
    @test_throws "requires ten_moment=true" yee_electron_pressure_tensor(fluid())
end
end # module
