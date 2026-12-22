# A plasma of two flowing ion populations in a small toroidal annulus, which a source can heat.

ring(T = Float64) = ToroidalAnnulusGrid((3, 4, 3); R0 = 2, r_inner = 1 / 4, r_outer = 1 / 2, T)

# Further populations and the options of the model are given by the caller.
function annulus(T = Float64; others = ParticleSet{3,T}[], options...)
    mesh, species = ring(T), ParticleSet{3,T}[]
    for (q, m, number_density) in ((1, 1, T(3 / 4)), (2, 3, T(1 / 4)))
        p = ParticleSet{3,T}(2 * 4 * 3; q, m)
        velocity = T.((1 / 64, -1 / 128, 1 / 32))
        load_toroidal_annulus_cold!(p, mesh; number_density, velocity)
        push!(species, p)
    end
    append!(species, others)
    _, u, v = mesh.op.coordinates
    # The pressure drives a flow, so that the heating acts on fields that change.
    pe0 = [T(1 + sinpi(2a) / 8 + cospi(2b) / 8) / 8 for _ = 1:3, a in u, b in v]
    beta0 = toroidal_annulus_vacuum_flux(mesh; strength = T(1 / 2))
    pressure_reservoir = (T(1 / 4), T(1 / 32))
    st = ToroidalAnnulusHybridPIC(mesh, species; beta0, pe0, pressure_reservoir, options...)
    return init!(st, species), species
end
