# Serial 3D ToroidalGrid. See docs/TOROIDAL_GRID_HYBRID.md for the references.
# Run the study without arguments. For independent process replay, give a new
# directory and "save", then the same directory and "load" in another process.
using HybridPlasmaPIC, LinearAlgebra, Serialization

const R0 = 3.5
const MINOR = 1.25
const FIELD = 0.8
const SPEED = 0.25
mesh(n) = ToroidalGrid(R0, MINOR, n, 4n, 4n)

# Aφ = ψ(r) cos(φ)/R with ψ = r²(1-r²/a²). Exact line integrals.
function manufactured(n)
    g = mesh(n)
    metrics = toroidal_metrics(g)
    edges = (zeros(gridsize(g)), zeros(n + 1, 4n, 4n), zeros(n + 1, 4n, 4n))
    for i = 1:n, k in eachindex(g.φ)
        r = (i - 1) * g.dr
        edges[3][i, :, k] .= r^2 * (1 - (r / MINOR)^2) * 2sin(g.dφ / 2) * cos(g.φ[k])
    end
    st = ToroidalHybridPIC(
        g,
        ParticleSet{3,Float64}(0);
        background_charge_density = 1,
        potential = edges,
    )
    s = toroidal_hybrid_snapshot(st)
    magnetic = bulk = all_current = axis = 0.0
    for k in eachindex(g.φ), j in eachindex(g.θ), i in eachindex(g.r)
        r, θ, φ = g.r[i], g.θ[j], g.φ[k]
        R = R0 + r * cos(θ)
        D = 2r - 4r^3 / MINOR^2
        er = (cos(φ) * cos(θ), sin(φ) * cos(θ), sin(θ))
        et = (-cos(φ) * sin(θ), -sin(φ) * sin(θ), cos(θ))
        ep = (-sin(φ), cos(φ), 0.0)
        b = (D * cos(φ) / R) .* et
        jr = -D * sin(φ) / R^2
        jp = -((D / r + 2 - 12r^2 / MINOR^2) / R - D * cos(θ) / R^2) * cos(φ)
        db = hypot((b .- s.magnetic[i, j, k])...)
        dj = hypot((jr .* er .+ jp .* ep .- s.current[i, j, k])...)
        volume = metrics.volume[i, j]
        magnetic += db^2 * volume
        all_current += dj^2 * volume
        i < n && (bulk += dj^2 * volume)
        i == 1 && (axis = max(axis, dj))
    end
    return (field = sqrt(magnetic), current = sqrt(all_current), interior = sqrt(bulk), axis = axis)
end

# A positive, cold mobile ion load, one physical volume per cell.
function flow(n)
    g = mesh(n)
    metrics = toroidal_metrics(g)
    ions = ParticleSet{3,Float64}(prod(gridsize(g)); q = 1.7, m = 0.94)
    for (p, cell) in enumerate(CartesianIndices(gridsize(g)))
        i, j, k = Tuple(cell)
        r = g.r[i]
        position = to_cartesian(g, r, g.θ[j], g.φ[k])
        for c = 1:3
            ions.x[c][p] = position[c]
        end
        ions.v[3][p] = SPEED * (1 - (r / MINOR)^2)^3
        ions.weight[p] = metrics.volume[i, j] / ions.q
    end
    return ToroidalHybridPIC(g, ions; toroidal_field = FIELD, permeability = 1.4)
end

function induction(n)
    st = flow(n)
    g, h = st.mesh, 0.001 / n^2
    t = toroidal_metrics(g)
    before = toroidal_hybrid_snapshot(st)
    loading = maximum(abs, before.density .- 1)
    step!(st, h)
    after = toroidal_hybrid_snapshot(st)
    weighted = scale = axis = 0.0
    for cell in CartesianIndices(gridsize(g))
        i, j, _ = Tuple(cell)
        r, θ = g.r[i], g.θ[j]
        # ∂t Bφ = -∂z(U Bφ), since the opening current vanishes.
        expected =
            6SPEED * r * sin(θ) / MINOR^2 * (1 - (r / MINOR)^2)^2 * (FIELD * R0) / (R0 + r * cos(θ))
        observed = (after.flux[3][cell] - before.flux[3][cell]) / h / t.area[3][i, j]
        error = abs(expected - observed)
        weighted += error^2 * t.volume[i, j]
        scale += expected^2 * t.volume[i, j]
        i == 1 && (axis = max(axis, error))
    end
    return (; relative = sqrt(weighted / scale), axis, loading)
end

function sample(f, operation, trial)
    r = @timed f()
    if trial > 0
        println(join((operation, trial, r.time, r.bytes, Sys.maxrss()), '\t'))
    end
    return r.value
end

function costs(dir, trial)
    h = 0.001 / 8^2
    st = sample(() -> flow(8), "setup", trial)
    sample(() -> step!(st, h), "step", trial)
    sample(() -> toroidal_hybrid_diagnostics(st), "diagnostics", trial)
    for (name, save, restore!) in
        (("raw", save_checkpoint, load_checkpoint!), ("archive", archive_run, load_archive!))
        path = joinpath(dir, name)
        sample(() -> save(path, st), name * "_save", trial)
        other = flow(8)
        sample(() -> restore!(other, path), name * "_restore", trial)
        isequal(st.state, other.state) || error("state changed in $name restart")
        trial == 1 && println(name, " file bytes ", filesize(path))
    end
end

function study()
    println("Julia ", VERSION, " CPU ", Sys.CPU_NAME, " threads ", Threads.nthreads())
    println("operation\ttrial\tseconds\tallocated_bytes\tprocess_peak_bytes")
    mktempdir() do dir
        for trial = 0:5
            costs(dir, trial)
        end
    end
    rows = map((4, 8, 16)) do n
        a, b = manufactured(n), induction(n)
        println("n=", n, " manufactured ", a, " live ", b)
        all(isfinite, a) && all(isfinite, b) || error("nonfinite measurement")
        b.loading < 1e-11 || error("inconsistent charge load")
        (; a, b)
    end
    for (family, observable, minimum_order) in (
        (:a, :field, 1.8),
        (:a, :interior, 1.6),
        (:a, :axis, 1.0),
        (:a, :current, 0.25),
        (:b, :relative, 1.6),
        (:b, :axis, 0.5),
    )
        values = [getproperty(getproperty(r, family), observable) for r in rows]
        orders = log2.(values[1:2] ./ values[2:3])
        println(family, " ", observable, " orders ", orders)
        all(isfinite, orders) && minimum(orders) > minimum_order ||
            error("unresolved $family $observable")
    end
    println("process peak bytes after refinement ", Sys.maxrss())
end

function replay(dir, mode)
    h = 0.001 / 8^2
    reference = joinpath(dir, "expected")
    if mode == "save"
        mkdir(dir)
        st = step!(flow(8), h)
        save_checkpoint(joinpath(dir, "raw"), st)
        archive_run(joinpath(dir, "archive"), st)
        save_checkpoint(reference, step!(st, h / 2))
    elseif mode == "load"
        expected = deserialize(reference)
        for (name, restore!) in (("raw", load_checkpoint!), ("archive", load_archive!))
            st = flow(8)
            restore!(st, joinpath(dir, name))
            step!(st, h / 2)
            mktempdir() do output
                path = joinpath(output, "actual")
                save_checkpoint(path, st)
                isequal(deserialize(path), expected) || error("$name unequal-step replay differs")
            end
            println(name, " replay matched all checkpoint values")
        end
    else
        error("expected save or load")
    end
end

isempty(ARGS) ? study() : replay(ARGS...)
