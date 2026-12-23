# Profiles of the absorbing layers and exact energies of the fields between them.
include("yee.jl")

"Depth of a place in half cells into the layers of axis `d`, from 0 to 1, for both faces."
function depths(g, cells, s, d)
    lower, upper = 2 .* cells[d]
    into(distance, width) = width == 0 ? Q(0) : max(Q(0), distance // Q(width))
    return into(lower - s[d], lower), into(s[d] - 2g.n[d] + upper, upper)
end

squares(F) = sum(a -> sum(abs2, Q.(a)), F)
energy(model, E, B) = prod(Q, model.g.dx) / 2 * (squares(E) + Q(model.c)^2 * squares(B))

"The work of a given current on the fields before and after its step."
work(g, old, new, impulse) =
    prod(Q, g.dx) / 2 * sum(c -> sum(Q.(impulse[c]) .* (Q.(old[c]) .+ Q.(new[c]))), 1:3)

"""
Energy of the wave that a layer of 16 cells returns, relative to the energy of the pulse.
`layer` puts the absorbing layer around the model.
"""
function returned(layer)
    g = YeeGrid((64,), (1.0,))
    model = MaxwellVacuum(g)
    pulse(x) = abs(x - 0.35) < 0.2 ? cospi((x - 0.35) / 0.4)^4 : 0.0
    model.fields.E[2] .= pulse.(yee_coordinates(g, :electric, 2)[1])
    model.fields.B[3] .= pulse.(yee_coordinates(g, :magnetic, 3)[1])
    absorber = init!(layer(model))
    start = em_field_energy(model)
    # The pulse moves over one length of the box, to the wall and back.
    foreach(_ -> step_maxwell!(absorber, absorber.dt), 1:128)
    return em_field_energy(model) / start
end

"Refused use of a layer that `build(vacuum)` makes, and of one that another call holds."
function check_layer_use(build, report)
    vacuum() = MaxwellVacuum(grid(Float64, (4,), (1,), (:pec,)))
    layer = init!(build(vacuum()))
    layer.busy[] = true
    calls = (
        () -> init!(layer),
        () -> step_maxwell!(layer, layer.dt),
        () -> report(layer),
        () -> em_field_energy(layer),
        () -> yee_poynting(layer),
        () -> yee_poynting_flux(layer),
        () -> save_checkpoint("no/file", layer),
        () -> load_checkpoint!(layer, "no/file"),
        () -> archive_run("no/file", layer; rng_seed = 1),
        () -> load_archive!(layer, "no/file"),
    )
    check_inputs(map(call -> "concurrent or reentrant" => call, calls)...)
    layer.busy[] = false
    # Fields that are not finite, or that a conducting wall does not allow.
    for (name, change!) in (
        "must be finite" => fields -> fields.B[2][1] = NaN,
        "conducting walls" => fields -> fields.E[2][1] = 1,
    )
        other, held = vacuum(), init!(build(vacuum()))
        foreach(change!, (other.fields, held.inner.fields))
        check_inputs(
            name => () -> build(other),
            name => () -> init!(held),
            name => () -> step_maxwell!(held, held.dt),
        )
    end
end
