# Ions between the walls of the toroidal annulus. The fields act in two half steps, and between
# them the ions fly freely from contact to contact.
const H = HybridPlasmaPIC
const Q = Rational{BigInt}

# In this section the highest points of both walls have the major radius 3.
const SHAPE = (;
    elongation = 1.5,
    Z0 = 0.5,
    vertical_shift = 0.25,
    radial_shift = -0.25,
    triangularity = 0.25,
)
# One point of each wall, a quarter turn apart.
const TOPS = ([3, 0, 11 // 8], [0, 3, 9 // 4])
const SPEED = 7 / 8

# Four ions of the second population fly up or down to these points. The first and the last one
# arrive in the middle of the first step, the other two in the middle of the second step.
const CONTACTS = (
    (; marker = 1, face = 1, step = 1),
    (; marker = 2, face = 1, step = 2),
    (; marker = 17, face = 2, step = 2),
    (; marker = 18, face = 2, step = 1),
)

# The flux of a uniform vertical magnetic field.
function vertical_flux(mesh, field)
    metric = H._tah_metric(mesh)
    beta = (zeros(3, 3, 3), zeros(3, 3, 3), zeros(3, 3, 3))
    for node in CartesianIndices(mesh.n)
        section, turn = H._tah_node(metric, H._ExactNumber(), node)
        along = H._tah_components(section.dual, turn, (0, 0, Q(field)))
        foreach(c -> beta[c][node] = section.J * along[c], 1:3)
    end
    return beta
end

# Without a field the model starts in its vacuum field, and without options it has no pressure.
function plasma(h; field = nothing, tracers = false, runner = false, options...)
    mesh = ToroidalAnnulusGrid((3, 3, 3); R0 = 3.0, r_inner = 0.5, r_outer = 1.0, SHAPE...)
    ions = [ParticleSet{3,Float64}(18; q = k, m = 2k - 1) for k = 1:2]
    for (k, p) in enumerate(ions)
        load_toroidal_annulus_cold!(p, mesh; number_density = 1 / k)
        p.id .= 100k .+ (1:18)
    end
    function start!(p, marker, radius, turn, speed)
        foreach(d -> p.x[d][marker] = (radius, 0.25, turn)[d], 1:3)
        foreach(d -> p.v[d][marker] = (0.0, 0.0, speed)[d], 1:3)
    end
    if tracers
        ions[2].weight .= 0
        # In a dense plasma the fastest waves are too slow to amplify the rounding errors of the
        # current within a step of an orbit.
        ions[1].weight .*= 64
        foreach(c -> ions[2].v[c] .= cos.((c + 2) .* (1:18)) ./ 8, 1:3)
    end
    for (; marker, face, step) in CONTACTS
        # The height changes by 7/4 of the radius, so this distance takes the time (step - 1/2)*h.
        distance = (step - 1 / 2) * h / 2
        place = face == 1 ? (distance, 0.0, -SPEED) : (0.5 - distance, 0.25, SPEED)
        start!(ions[2], marker, place...)
    end
    if runner
        # This ion without weight leaves the inner wall at once. It loses half of its speed there
        # and reaches the outer wall after h/2.
        ions[1].weight[3] = 0
        start!(ions[1], 3, 0.0, 0.0, -7 / 2h)
    end
    beta0 = field === nothing ? nothing : vertical_flux(mesh, field)
    return init!(ToroidalAnnulusHybridPIC(mesh, ions; beta0, options...), ions), ions
end

const MIXED = (;
    particle_boundary = :mixed,
    wall_laws = (
        inner = (law = :restitution, coefficient = 0.5),
        outer = (law = :thermal, temperature = 1 / 32, seed = 7, angular_velocity = -1 / 4),
    ),
)
const PASSIVE = (; particle_boundary = :restitution, wall_restitution = (0.5, 0.75))
const ELASTIC = (;
    particle_boundary = :mixed,
    wall_laws = (inner = :specular, outer = (law = :restitution, coefficient = 1.0)),
)
