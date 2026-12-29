using Test, HybridPlasmaPIC
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
include(joinpath(pwd(), "test/models/support/heated_annulus.jl"))
include(joinpath(pwd(), "test/models/support/saved_states.jl"))
@show VERSION pathof(H) Threads.nthreads()
const STEP, SITE = 1 / 1024, (2, 2, 2)
# The launch lasts one and a half steps. All its power in the annulus goes to one ring of nodes.
const RATE, LIMIT = Q(1 // 16), 3Q(STEP) / 2
function source(envelope = nothing)
    power = zeros(Q, 3, 5)
    power[2, 2] = RATE
    # The third population, with the charge 3 and the mass 5, is the second one of the ray.
    receiver, shares = (3, 2, 3.0, 5.0), (Q(1 // 4), 3RATE, Q(1 // 64))
    geometry = H._tah_rf_geometry(ring())
    return H._TAHIonRFHeating{Float64}(geometry, receiver..., power, shares..., 1, envelope, LIMIT)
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
function stepped(count, ion_rf_heating = source())
    run = annulus(; others = [pair()], ion_rf_heating)
    foreach(_ -> step!(run..., STEP), 1:count)
    return run
end
report(run) = toroidal_annulus_diagnostics(run...).ion_rf_heating
function damage()
    run = stepped(4)
    saved = H._checkpoint_state(run...)
    prior = report(run).cumulative_work
    @show saved.ion_rf_phase.opening_work prior saved.ion_rf_phase.last_work
    for kind in (:momentum, :stored),
        delta in (
            zero(Q),
            Q(1),
            Q(1 // 3),
            kind == :momentum ? 5Q(nextfloat(0.0)) / 2^11 : 5Q(nextfloat(0.0))^2 / 2^12,
        )

        dest = stepped(0)
        candidate = if kind == :momentum
            put(x -> x + delta, :ion_rf_phase, :opening_work, :momentum, 1)(saved)
        else
            at = put(x -> x + delta, :ion_rf_phase, :opening_work, :stored)(saved)
            put(x -> x - delta, :rk_defect)(at)
        end
        try
            H._restore_checkpoint_state!(dest..., candidate)
            new = report(dest).cumulative_work
            @show kind Float64(delta) iszero(delta) :accepted Float64(
                new.cartesian_momentum_residual[1] - prior.cartesian_momentum_residual[1],
            ) Float64(new.stored - prior.stored)
        catch e
            @show kind Float64(delta) e
        end
    end
end
damage()
