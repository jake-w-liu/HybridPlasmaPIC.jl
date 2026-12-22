# The plasma of the tests of the implicit hybrid model.
const H = HybridPlasmaPIC
# The code of these files runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

# The cells are so small that one step turns the shortest whistler by 20 radians, and only an
# implicit step stays stable.
const CELLS, LENGTHS, STEP = (5, 3), (5 / 8, 1 / 2), 1 / 16
const SPACING = LENGTHS ./ CELLS
const VOLUME = prod(SPACING)
const GUIDE, DRIFT, REST = (1 / 2, 1 / 4, 1), (1 / 2, 1 / 4, 1 / 8), (0, 0, 0)

# The gain of the heating rises from 0 to 1 in one unit of time and falls back in another.
const PULSE = (times = (0, 1, 2), gains = (0, 1, 0))
const POWER = [64.0 + 8i - 4j for i = 1:5, j = 1:3]

const GYROTROPIC = EvolvingCGLElectrons()
aligned(along, across) =
    FieldAlignedConductingElectrons(5 / 3; κ_parallel = along, κ_perpendicular = across)
# The same type of electrons conducts heat along and across the field, or not at all.
conducting(along, across) = FieldAlignedSpitzerConductingElectrons(
    5 / 3;
    κ_parallel = along,
    κ_perpendicular = across,
    electron_mass = 1,
    reference_temperature = 3 / 4,
)
const CONDUCTING, ADIABATIC = conducting(1 / 8, 1 / 32), conducting(0, 0)

# Fifteen ions with q = m = 1, one for each cell, and three with q = 2 and m = 3 carry a wave of
# all quantities. Without the wave the plasma is uniform, and the three ions have no weight.
function plasma(
    closure;
    wave = 1 / 4,
    drift = DRIFT,
    numbers = (15, 3),
    shape = CIC(),
    resistivity = 0,
    ready = true,
    options...,
)
    species = map((n, q, m) -> ParticleSet{2,Float64}(n; q, m), [numbers...], [1, 2], [1, 3])
    for (s, p) in enumerate(species), i in eachindex(p.weight)
        p.weight[i] = s == 1 ? VOLUME : wave * VOLUME / 4
        cell = Tuple(CartesianIndices(CELLS)[i])
        for d = 1:2
            p.x[d][i] = SPACING[d] * (cell[d] - 1 / 2 + wave * sin(3i + d) / 3)
        end
        for c = 1:3
            p.v[c][i] = drift[c] + wave * sin(i + 2c + s) / 2
        end
    end
    grid, model = FourierGrid(CELLS, LENGTHS), HybridModel(closure; η = resistivity)
    controls = (; nonlinear_rtol = 1e-12, max_newton = 60)
    st = ImplicitHybridStepper(grid, model, shape, species; controls..., options...)
    for j = 1:3, i = 1:5
        st.fields.B[1][i, j] = GUIDE[1] + wave * cospi(2j / 3) / 4
        st.fields.B[2][i, j] = GUIDE[2] + wave * sinpi(2i / 5) / 2
        st.fields.B[3][i, j] = GUIDE[3] + wave * cos(i - 2j) / 2
        st.fields.pe[i, j] = 1 / 2 + wave * sin(i + 2j) / 8
        closure isa EvolvingCGLElectrons || continue
        gyrotropic_electron_pressures(st).parallel[i, j] = 3 / 4 + wave * cos(2i - j) / 8
    end
    ready && init!(st, species)
    return st, species
end

near(a, b, limit) = all(<=(limit), abs.(a .- b))
