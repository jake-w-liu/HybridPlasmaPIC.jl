# Run ONLY against c1b7edc5. Prepare both historical schemas with the
# parent's replay and write paths. Schema 1 is a synthetic old step.
using HybridPlasmaPIC
const H = HybridPlasmaPIC

function write_history(dir, legacy)
    g = ToroidalGrid(3.5, 1.25, 4, 7, 9)
    p = ParticleSet{3,Float64}(1; q = 1.7, m = 0.94)
    p.x[1][1], p.x[2][1], p.x[3][1] = to_cartesian(g, 0.3, 0.7, 1.1)
    p.v[3][1] = 0.1
    st = ToroidalHybridPIC(g, p; toroidal_field = 0.8, background_charge_density = 1.0)
    h = 0.001
    if legacy
        state = H._tg_rk4(g, toroidal_metrics(g), st.configuration, st.state, h, true)
        H._tg_publish!(st, state, st.state, 0.0, h, 1, h, true)
    else
        step!(st, h)
    end
    mkdir(dir)
    save_checkpoint(joinpath(dir, "raw"), st)
    archive_run(joinpath(dir, "archive"), st)
    step!(st, h / 2)
    save_checkpoint(joinpath(dir, "expected"), st)
    println("wrote schema ", legacy ? 1 : 2, " with Julia ", VERSION)
end

isdefined(H, :_TG_SCHEMA) && error("Run this fixture with the c1b7edc5 parent environment")
for (schema, dir) in enumerate(ARGS)
    write_history(dir, schema == 1)
end
