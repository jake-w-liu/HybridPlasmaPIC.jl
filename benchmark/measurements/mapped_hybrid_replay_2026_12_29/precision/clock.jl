using HybridPlasmaPIC, LinearAlgebra, Serialization, Test
BLAS.set_num_threads(1)
function cold_wall(T, wall = :specular)
    mesh = ToroidalAnnulusGrid((3, 3, 3); R0 = 3, r_inner = 0.5, r_outer = 1, T)
    p = ParticleSet{3,T}(18)
    load_toroidal_annulus_cold!(p, mesh; number_density = 1)
    beta0 = ntuple(_ -> zeros(T, mesh.n), 3)
    return init!(ToroidalAnnulusHybridPIC(mesh, [p]; particle_boundary = wall, beta0))
end
function alter_time(saved, time)
    r = saved.last_report
    fields = ntuple(i -> i == 1 ? time : getfield(r, i), fieldcount(typeof(r)))
    return (; saved..., time, last_report = HybridPlasmaPIC._TAHMaterialStepReport(fields...))
end
function clock_challenge(T)
    st = cold_wall(T)
    q = nextfloat(zero(T))
    for k = 1:2
        step!(st, st.owners, 2q)
    end
    saved = HybridPlasmaPIC._checkpoint_state(st)
    for (n, t) in ((2, 3), (2, 5), (3, 4))
        s = alter_time(saved, T(t) * q)
        if n > 2
            r = s.last_report
            fields = ntuple(i -> i == 2 ? n : getfield(r, i), fieldcount(typeof(r)))
            s = (; s..., step = n, last_report = HybridPlasmaPIC._TAHMaterialStepReport(fields...))
        end
        admitted = try
            HybridPlasmaPIC._restore_checkpoint_state!(st, s)
            true
        catch e
            println(sprint(showerror, e))
            false
        end
        println((; T, n, t, admitted))
        HybridPlasmaPIC._restore_checkpoint_state!(st, saved)
    end
end
for T in (Float32, Float64)
    clock_challenge(T)
end
