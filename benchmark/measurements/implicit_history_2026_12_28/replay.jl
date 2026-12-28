using HybridPlasmaPIC
const H = HybridPlasmaPIC
function exercise(boundary, schedule)
    g = YeeGrid((4,), (4.0,); boundaries = (boundary,))
    ps = [ParticleSet{1,Float64}(1; q = 0, m = 1)]
    ps[1].x[1][1] = 1.0
    st = ImplicitYeeEMPICStepper(
        g,
        ps;
        shape = YeeTriangularCloud(0.5),
        particle_boundary = boundary === :periodic ? :periodic : :reject,
        subcycles = schedule,
    )
    init!(st, ps)
    step!(st, ps, 1 / 4)
    r = st.last_report
    @assert iszero(r.delta_field) && iszero(r.delta_kinetic) && iszero(r.energy_change)
    st.fields.E[2][2] = 1
    for (op, f) in (
        (:diagnose, () -> implicit_yee_em_diagnostics(st).total),
        (:zero, () -> step!(st, ps, 0).time[]),
        (:save, () -> save_checkpoint(tempname(), st, ps)),
        (:step, () -> step!(st, ps, 1 / 16).time[]),
    )
        result = try
            f()
        catch err
            sprint(showerror, err)
        end
        println((; boundary, schedule, op, result))
        flush(stdout)
    end
end
exercise(:periodic, 2)
exercise(:pec, nothing)
exercise(:pec, 2)
