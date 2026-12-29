using HybridPlasmaPIC, LinearAlgebra
BLAS.set_num_threads(1)
function time_case(label, f)
    f()
    val = [@timed(f()) for _ = 1:7]
    median(f) = sort(map(f, val))[4]
    println((;
        label,
        micros = round(median(v -> v.time) * 1e6, digits = 2),
        bytes = median(v -> v.bytes),
        peak = Sys.maxrss(),
    ))
end
function check_cost()
    g = ToroidalGrid(4, 1, 13, 16, 15)
    n = gridsize(g)
    fields = ntuple(d -> [cos(I[1] + I[2] / 2 + I[3] / 3 + d) for I in CartesianIndices(n)], 3)
    time_case("metric", () -> metric_divergence(g, fields...))
    time_case("shear.init", () -> forcefree(Float64, 0; tracer = true))
    st = forcefree(Float64, 0; tracer = true)
    time_case("shear.step", () -> step!(st, st.owners, 1 / 32))
    time_case("shear.diag", () -> sheared_hybrid_diagnostics(st))
    raw = joinpath(pwd(), "shear.raw")
    time_case("shear.save", () -> save_checkpoint(raw, st))
    time_case("shear.restore", () -> load_checkpoint!(st, raw))
    time_case("wall.init", () -> cold_wall(Float64))
    wall = cold_wall(Float64)
    time_case("wall.step", () -> step!(wall, wall.owners, 1 / 32))
    time_case("wall.diag", () -> toroidal_annulus_diagnostics(wall))
    raw = joinpath(pwd(), "wall.raw")
    time_case("wall.save", () -> save_checkpoint(raw, wall))
    time_case("wall.restore", () -> load_checkpoint!(wall, raw))
end
check_cost()
