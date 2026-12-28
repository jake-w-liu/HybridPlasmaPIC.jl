const STEP, SITE = 1 / 1024, (2, 2, 2)
# The launch lasts one and a half steps. All its power in the annulus goes to one ring of nodes.
const RATE, LIMIT = Q(1 // 16), 3Q(STEP) / 2
function source()
    power = zeros(Q, 3, 5)
    power[2, 2] = RATE
    # The third population, with the charge 3 and the mass 5, is the second one of the ray.
    receiver, shares = (3, 2, 3.0, 5.0), (Q(1 // 4), 3RATE, Q(1 // 64))
    geometry = H._tah_rf_geometry(ring())
    return H._TAHIonRFHeating{Float64}(geometry, receiver..., power, shares..., 1, nothing, LIMIT)
end
# One ion waits at the site. The other crosses into it along the torus in the third step.
function pair()
    mesh, markers = ring(), ParticleSet{3,Float64}(2; q = 3, m = 5)
    node = ntuple(d -> mesh.op.coordinates[d][SITE[d]], 3)
    foreach(d -> markers.x[d] .= node[d] + mesh.dx[d] / 8, 1:3)
    edge = (markers.x[1][1], markers.x[2][1], node[3] + mesh.dx[3] / 2)
    reach = mesh.dx[3] / 1024
    chord = to_cartesian(mesh, edge .+ (0, 0, reach)) .- to_cartesian(mesh, edge)
    speed = 1 / 4
    markers.x[3][2] = edge[3] + 5 / 2 * STEP * speed * reach / hypot(chord...)
    foreach((v, c) -> v .= (0, -speed * c / hypot(chord...)), markers.v, chord)
    markers.weight .= (2.0^-10, 2.0^-9)
    markers.id .= 101:102
    return markers
end
    function first_kick(heat, dt)
        mesh, entering = ring(), pair()
        ions = ParticleSet{3,Float64}(4; q = 3, m = 5)
        for d = 1:3
            ions.x[d][1:2] .= entering.x[d]
            ions.v[d][1:2] .= entering.v[d]
            ions.x[d][3:4] .= mesh.op.coordinates[d][(2, 2, 1)[d]]
            ions.v[d][3:4] .= 0
        end
        ions.weight[1:2] .= entering.weight
        ions.weight[3:4] .= 1 / 128
        ions.id .= 101:104
        edge = (ions.x[1][4] + mesh.dx[1] / 2, ions.x[2][4], ions.x[3][4])
        reach = mesh.dx[1] / 1024
        chord = to_cartesian(mesh, edge .+ (reach, 0, 0)) .- to_cartesian(mesh, edge)
        speed = 1 / 4
        ions.x[1][4] = edge[1] - 1.5 * STEP * speed * reach / hypot(chord...)
        for d = 1:3
            ions.v[d][4] = speed * chord[d] / hypot(chord...)
        end
        run = annulus(; others = [ions], ion_rf_heating = heat)
        step!(run..., dt)
        return run
    end
