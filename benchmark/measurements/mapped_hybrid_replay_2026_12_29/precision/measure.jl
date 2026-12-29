using HybridPlasmaPIC, LinearAlgebra
BLAS.set_num_threads(1)
println((;
    VERSION,
    threads = Threads.nthreads(),
    blas = BLAS.get_num_threads(),
    source = pathof(HybridPlasmaPIC),
))
function timecheck(name, f, n = 25)
    f()
    val = [@timed(f()) for _ = 1:n]
    med(f) = sort(map(f, val))[(n+1)÷2]
    println((;
        name,
        n,
        micros = round(med(v -> v.time) * 1e6, digits = 2),
        bytes = med(v -> v.bytes),
        peak = Int(Sys.maxrss()),
    ))
end
function wall_cost()
    mesh = ToroidalAnnulusGrid((3, 3, 3); R0 = 3, r_inner = 0.5, r_outer = 1)
    p = ParticleSet{3,Float64}(18)
    load_toroidal_annulus_cold!(p, mesh; number_density = 1)
    beta0 = ntuple(_ -> zeros(3, 3, 3), 3)
    wall = init!(ToroidalAnnulusHybridPIC(mesh, [p]; particle_boundary = :specular, beta0))
    for i = 1:8
        step!(wall, wall.owners, 1 / 32)
    end
    raw = joinpath(pwd(), "wall-cost.raw")
    save_checkpoint(raw, wall)
    timecheck("wall.restore", () -> load_checkpoint!(wall, raw))
    @assert wall.time == 0.25 && wall.step == 8
end
function shear_cost(m)
    mesh = PeriodicShearGrid(FourierGrid((3, 3, 3), (1.0, 3.0, 2.0)); amplitude = 0.25)
    a, b = ParticleSet{3,Float64}(27m^3), ParticleSet{3,Float64}(1)
    load_sheared_uniform!(a, mesh; number_density = 1, particles_per_axis = m)
    b.weight[1] = 0
    b.x[1][1], b.x[2][1], b.x[3][1] = 0.25, 0.375, 0.875
    st = init!(ShearedPeriodicHybridPIC(mesh, [a, b]; Te = 0, B0 = (0, 0, 0)))
    timecheck("shear.step.$m", () -> step!(st, st.owners, 1 / 32))
    @assert st.time == 26 / 32 && st.step == 26 && maximum(abs, st.fields.n .- 1) < 64eps()
end
shear_cost(1)
shear_cost(2)
wall_cost()
