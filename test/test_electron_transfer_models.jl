module TestElectronTransferModels
using HybridPlasmaPIC, Test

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
