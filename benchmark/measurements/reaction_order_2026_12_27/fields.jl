# Explore the limits of a residual check on paired EMPIC schema 1.
# The four-node periodic derivative annihilates the mean and Nyquist modes.
using HybridPlasmaPIC, Serialization, FFTW
@assert Threads.nthreads() == 1
FFTW.set_num_threads(1)

function pairs4(T)
    g = FourierGrid((4,), (one(T),))
    ps = [ParticleSet{1,T}(1; q = -1, m = 1), ParticleSet{1,T}(1; q = 1, m = 4)]
    for (k, p) in enumerate(ps)
        p.x[1][1] = 1 / 4
        p.id[1] = k
        p.weight[1] = 1
    end
    return PairedEMPICStepper(g, ps; pair_rate = 0, pair_capacity = 4, pair_weight = 1, n_sub = 1)
end

divergence(E) = maximum(abs, pi .* (circshift(E, -1) .- circshift(E, 1)))

function direct(T, file)
    s = init!(pairs4(T))
    step!(s, T(1 / 8))
    save_checkpoint(file, s)
    orig = deserialize(file)
    @assert orig.schema in (1, 2)
    old =
        orig.schema == 1 ? orig :
        merge(Base.structdiff(orig, (; field_sha256 = nothing)), (schema = 1,))
    for (name, E) in
        (("DC", fill(T(1), 4)), ("Nyquist", T[1, -1, 1, -1]), ("active", T[0, 50, 0, -50]))
        orig.inner.fields.E[1] .= E
        if orig.schema == 2
            serialize(file, orig)
            try
                load_checkpoint!(s, file)
                error("changed field passed a schema 2 restore")
            catch err
                err isa ArgumentError &&
                    occursin("physical fields differ", sprint(showerror, err)) || rethrow()
            end
        end
        serialize(file, old)
        load_checkpoint!(s, file)
        @assert all(iszero, s.inner.rho_np1)
        active = divergence(E)
        cont = charge_conservation_residual(s.inner, s.inner.last_sub_dt[])
        @assert iszero(cont) && (name == "active" ? active ≈ T(100pi) : iszero(active))
        step!(s, T(1 / 8))
        @assert only(s.species[1].v[1]) == -E[2] / 8
        println((; T, name, active, cont, v = s.species[1].v[1]))
    end
    # Search for a finite initial projection whose cancellation leaves a
    # large absolute error. The first such sample can depend on the FFT plan.
    for j = 1:255
        amplitude = ldexp(T(1 + j / 256), precision(T) + 4)
        w = pairs4(T)
        w.inner.E[1] .= T[0, amplitude, 0, -amplitude]
        init!(w)
        E = w.inner.E[1]
        active = divergence(E)
        if active > 0
            @assert all(iszero, w.inner.rho_np1)
            save_checkpoint(file, w)
            u = pairs4(T)
            load_checkpoint!(u, file)
            @assert isequal(u.inner.E[1], E)
            println((;
                T,
                j,
                amplitude,
                E,
                active,
                relative = active / (amplitude * 2pi),
                sample = "valid ordinary record",
            ))
            return
        end
    end
    println("no cancellation sample")
end

mktempdir() do directory
    for T in (Float32, Float64)
        direct(T, joinpath(directory, "field"))
    end
end
