# Power that rays lose inside an annulus, and its arrival at the electrons and ions there.
using HybridPlasmaPIC, Random, Test, Main.TestSupport
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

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

@testset "Raycon absorption reaches annulus electrons and ions in full" begin
    mesh = ToroidalAnnulusGrid((3, 3, 3); R0 = 2, r_inner = 1 / 4, r_outer = 1 / 2, T = Float64)
    prob = H.Raycon.cmod_parameters()
    units = PlasmaUnits(1e20, 1.0, prob.cnst.mp, prob.cnst.e, 4e-7 * pi, prob.cnst.c)
    # One segment at r = 0.35 in the outer midplane and one outside the annulus.
    y = [2.3 2.4 2.9; 0.0 0.0 0.0; 0.0 0.0 0.0; 0.0 0.0 0.0]
    dep = [0.0 0.1 0.15; 0.0 0.2 0.3; 0.0 0.05 0.05]
    path = (sigma = [0.0, 1.0, 2.0], y, dep, status = :end_of_span)
    trace = (rays = [(status = :end_of_span,)], amplitude = [path])
    electrons = raycon_annulus_heating(mesh, prob, trace; electron_species = 1, electron_power = 3)
    @test electrons.annulus_power == 3 * Q(0.1) / Q(0.15)
    receiver = (ion_species = 2, population = 1, ion_power = 1 / 4, deposition_scale = 1)
    heating = raycon_annulus_ion_heating(mesh, units, prob, trace; receiver...)
    power = heating.node_power
    @test heating.annulus_power == Q(0.2) / 4 == mesh.n[3] * sum(power)
    @test heating.outside_power == (Q(0.3) - Q(0.2)) / 4
    # Linear weights reproduce the segment midpoint, here to decimal rounding.
    radius = 1 / 4 + sum((i - 1) / 8 * power[i, j] for i = 1:3, j = 1:3) / sum(power)
    @test abs(radius - 0.35) <= 1e-14

    # The joint map splits one launch between two receivers and the remainder.
    receivers = ((ray_species = 2,), (ray_species = 3,))
    launch = (; receivers, launch_power = Q(1 // 4), calibration = Q(1))
    powers, shares = H._tah_joint_ion_ray_maps(mesh, prob, trace, launch)
    @test powers[1] == power && mesh.n[3] * sum(powers[2]) == Q(0.05) / 4
    @test sum(sum, shares.receivers) + shares.other + shares.unallocated == Q(1 // 4)

    # The plasma rests in equilibrium, so its kinetic energy is the ion RF work.
    h, rate = 1 / 1024, Q(1 // 1024)
    for source in ((rf_heating = electrons,), (ion_rf_heating = heating,))
        p = ParticleSet{3,Float64}(144; q = 1, m = 2)
        load_toroidal_annulus_cold!(p, mesh; number_density = 1, particles_per_cell = (2, 2, 2))
        beta0 = toroidal_annulus_vacuum_flux(mesh; strength = 1.0)
        plasma = (; beta0, pe0 = fill(1 / 8, mesh.n), pressure_reservoir = (1 / 8, 1 / 8))
        st = ToroidalAnnulusHybridPIC(mesh, [p]; plasma..., source...)
        init!(st, [p])
        step!(st, [p], h)
        d = toroidal_annulus_diagnostics(st, [p])
        if haskey(source, :rf_heating)
            @test d.rf_heating.cumulative_work == rate * electrons.annulus_power
            continue
        end
        mapped, receipt = rate * heating.annulus_power, d.ion_rf_heating
        @test iszero(receipt.total_pending) && receipt.cumulative_work.ideal == mapped
        @test receipt.cumulative_partition.mapped_absorption == mapped
        energy = sum(i -> p.weight[i] * sum(v -> v[i]^2, p.v), eachindex(p.weight))
        @test isapprox(energy, Float64(mapped); rtol = 1e-10)
        # Equilibrium velocities near 1e-14 times the mass 15 bound the momentum.
        @test all(v -> abs(sum(p.weight .* v)) <= 1e-12, p.v)
    end
end
