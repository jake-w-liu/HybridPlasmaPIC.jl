using HybridPlasmaPIC, Serialization, Test
const H = HybridPlasmaPIC
change(rec; kw...) =
    typeof(rec)((get(kw, name, getfield(rec, name)) for name in fieldnames(typeof(rec)))...)
function witness(f)
    try
        f()
        return "ACCEPT"
    catch e
        return "REJECT $(sprint(showerror,e))"
    end
end
function shear(T, n; opts...)
    mesh = PeriodicShearGrid(FourierGrid(n, T.((3, 3, 3))); amplitude = 0.25)
    ions = ParticleSet{3,T}(prod(n))
    load_sheared_uniform!(ions, mesh; number_density = 1)
    return ShearedPeriodicHybridPIC(mesh, [ions]; Te = 0, opts...)
end
function shear_control(T)
    for nz in (3, 5, 7, 9, 11, 13, 15, 17, 21, 23, 27, 31)
        st = shear(T, (3, 3, nz))
        outcome = witness(() -> init!(st))
        if outcome != "ACCEPT"
            c = init!(shear(T, (3, 3, nz); div_atol = 1024eps(T)))
            println(
                "shear B=(0,0,1) ",
                T,
                " nz=",
                nz,
                " ",
                outcome,
                " beta3=",
                extrema(c.beta[3]),
                " relaxed_control=",
                c.last_report,
            )
        end
    end
    for role in (:metric, :kvec, :kfull)
        initial = shear(T, (3, 3, 3))
        mesh = initial.mesh
        tracers = ParticleSet{3,T}(3)
        fill!(tracers.weight, 0)
        data = role == :metric ? mesh._s : getproperty(mesh.logical, role)[1]
        tracers.x = (data, tracers.x[2], tracers.x[3])
        start = copy(data)
        outcome = witness(
            () -> init!(ShearedPeriodicHybridPIC(mesh, [initial.owners[1], tracers]; Te = 0)),
        )
        println(
            "shear storage alias ",
            T,
            " ",
            role,
            " ",
            outcome,
            " before=",
            start,
            " after=",
            data,
            " damaged=",
            !isequal(start, data),
        )
    end
    st = init!(shear(T, (3, 3, 3); B0 = (1, 1, 1)))
    before = extrema(st.fields.B[1])
    fill!(st.mesh._s, 0)
    outcome = witness(() -> step!(st, st.owners, T(0.00001)))
    println(
        "shear metric tamper ",
        T,
        " ",
        outcome,
        " before=",
        before,
        " after=",
        extrema(st.fields.B[1]),
    )
    flush(stdout)
end
function annulus(T)
    mesh = ToroidalAnnulusGrid((3, 5, 3); R0 = T(3), r_inner = T(0.5), r_outer = T(1), T)
    p = ParticleSet{3,T}(30)
    load_toroidal_annulus_cold!(p, mesh; number_density = 1)
    st = init!(ToroidalAnnulusHybridPIC(mesh, [p]; pe0 = 0.25))
    for advance in (false, true)
        advance && step!(st, st.owners, T(2.0^-12))
        s = H._checkpoint_state(st)
        z = s.last_endpoint
        forged = z.divergence_tolerance
        z1 = change(z; divergence = forged)
        r1 = isnothing(s.last_report) ? nothing : change(s.last_report; endpoint = z1)
        bad = merge(s, (last_endpoint = z1, last_report = r1))
        mktempdir() do d
            file = joinpath(d, "forged")
            serialize(file, bad)
            result = witness(() -> load_checkpoint!(st, file))
            result2 = witness(() -> archive_run(file, st))
            println(
                "annulus forged divergence ",
                T,
                " step=",
                s.step,
                " original=",
                Float64(z.divergence),
                " forged=",
                Float64(forged),
                " restored=",
                Float64(st.last_endpoint.divergence),
                " raw=",
                result,
                " archive=",
                result2,
            )
        end
        H._restore_checkpoint_state!(st, s)
    end
    flush(stdout)
end
function torus(T)
    for aspect in (3.5, 10, 100, 1000, 1e6, 1e8)
        g = ToroidalGrid(aspect, 1, 8, 32, 32; T)
        metrics = toroidal_metrics(g)
        p = ParticleSet{3,T}(prod(gridsize(g)))
        weights = H._tg_weights(g)
        worst = 0.0
        for (i, c) in enumerate(CartesianIndices(gridsize(g)))
            a, b, d = Tuple(c)
            pt = to_cartesian(g, g.r[a], g.θ[b], g.φ[d])
            p.x[1][i], p.x[2][i], p.x[3][i] = pt
            p.weight[i] = metrics.volume[a, b]
        end
        outcome = witness() do
            st = ToroidalHybridPIC(g, p; toroidal_field = 0.85)
            s = toroidal_hybrid_snapshot(st)
            println(
                "grid quiet ",
                T,
                " aspect=",
                aspect,
                " density max deviation=",
                maximum(abs, s.density .- 1),
                " unit-scaled current=",
                maximum(v -> hypot(v...), s.current),
                " unit-scaled E=",
                maximum(v -> hypot(v...), s.electric),
            )
        end
        outcome == "ACCEPT" || println("grid quiet ", T, " aspect=", aspect, " ", outcome)
    end
    flush(stdout)
end
for T in (Float32, Float64)
    shear_control(T)
    torus(T)
end
for T in (Float32, Float64)
    annulus(T)
end
