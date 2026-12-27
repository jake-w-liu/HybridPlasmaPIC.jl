# Alternate two evaluations on exactly the same accepted phase. An
# evaluation writes the proposed particles and fields without publishing.
include("coupled.jl")
const C = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)

function convert_velocity!(status, velocity, u, c, count)
    p = C._ch_index()
    if p <= count
        @inbounds v, ok = C._cexr_physical((u[1][p], u[2][p], u[3][p]), c)
        ok || C._ch_flag!(status, 4, p, 1)
        @inbounds for d = 1:3
            velocity[d][p] = v[d]
        end
    end
    return nothing
end

function separate!(st, rows, work)
    c, g, f = st.configuration, st.g, st.candidate
    label = "separate proper velocity and drift"
    fill!(st.status, Int64(0))
    for (i, (ps, w)) in enumerate(zip(rows, work))
        k = length(ps.weight)
        C._ch_enqueue!(
            st,
            label,
            C._cex_velocity!,
            k,
            w.next,
            w.u,
            ps.x,
            st.fields.E,
            g.dx,
            g.n,
            st.shape,
            c.half_kick[i],
        )
        C._ch_enqueue!(st, label, convert_velocity!, k, w.v, w.next, c.relativistic_c)
        C._ch_enqueue!(st, label, C._cex_drift!, k, w.x, ps.x, w.v, w.offsets, g.L, st.dt)
    end
    C._ch_status!(st.status, st.stream, label)
    C._cex_scatter!(st, f, rows, map(w -> w.x, work))
    C._cex_poisson_solve!(st, f; finish = false)
    for (i, (ps, w)) in enumerate(zip(rows, work))
        k = length(ps.weight)
        C._ch_enqueue!(
            st,
            label,
            C._cex_velocity!,
            k,
            w.next,
            w.next,
            w.x,
            f.E,
            g.dx,
            g.n,
            st.shape,
            c.half_kick[i],
        )
        C._ch_enqueue!(st, label, convert_velocity!, k, w.v, w.next, c.relativistic_c)
    end
    C._ch_status!(st.status, st.stream, label)
    return nothing
end
# Earlier combined stencil and conversion trial.
# At the first kick the physical velocity goes straight into the drift.
# The closing kick stores it in public precision. Both kicks store u.
function _cexr_kick!(status, next, proper, x, E, dx, n, shape, kick, c, velocity, drift, count)
    p = C._ch_index()
    if p <= count
        field = C._cx_force_at(status, E, x, dx, n, shape, p)
        @inbounds u =
            ntuple(d -> C._cex_impulse(status, proper[d][p], kick, field[d], p, d), Val(3))
        v, valid = C._cexr_physical(u, c)
        if !valid
            C._ch_flag!(status, 4, p, 1)
            return nothing
        end
        @inbounds for d = 1:3
            next[d][p] = u[d]
        end
        if drift === nothing
            @inbounds for d = 1:3
                velocity[d][p] = v[d]
            end
        else
            C._cex_drift_at!(status, drift.out, x, v, drift.offsets, drift.L, drift.h, p)
        end
    end
    return nothing
end

function long_stencil!(st, rows, work)
    c = st.configuration
    g = st.g
    f = st.candidate
    field = st.fields
    label = "relativistic Cartesian kick and drift"
    fill!(st.status, Int64(0))
    for (i, (ps, w)) in enumerate(zip(rows, work))
        k = length(ps.weight)
        x, u, offsets = ps.x, w.u, w.offsets
        drift = (; out = w.x, offsets, L = g.L, h = st.dt)
        C._ch_enqueue!(
            st,
            label,
            _cexr_kick!,
            k,
            w.next,
            u,
            x,
            field.E,
            g.dx,
            g.n,
            st.shape,
            c.half_kick[i],
            c.relativistic_c,
            nothing,
            drift,
        )
    end
    C._ch_status!(st.status, st.stream, label)
    C._cex_scatter!(st, f, rows, map(w -> w.x, work))
    C._cex_poisson_solve!(st, f; finish = false)
    label = "relativistic Cartesian scatter, Poisson and final kick"
    for (i, (ps, w)) in enumerate(zip(rows, work))
        k = length(ps.weight)
        C._ch_enqueue!(
            st,
            label,
            _cexr_kick!,
            k,
            w.next,
            w.next,
            w.x,
            f.E,
            g.dx,
            g.n,
            st.shape,
            c.half_kick[i],
            c.relativistic_c,
            w.v,
            nothing,
        )
    end
    C._ch_status!(st.status, st.stream, label)
    return nothing
end

function proposed(st)
    f = st.candidate
    motion = map(st.motion) do w
        (
            map(Array, w.x),
            map(Array, w.v),
            map(Array, w.next),
            w.offsets === nothing ? nothing : map(Array, w.offsets.proposed),
        )
    end
    return (Array(f.rho), map(Array, f.E), motion)
end
function bench(st, f::F) where {F}
    CUDA.synchronize()
    t = CUDA.@timed f(st, st.species, st.motion)
    return (; us = t.time * 1e6, host = t.cpu_bytes, device = t.gpu_bytes)
end
function trace(st, f::F) where {F}
    r = (CUDA.@profile external = false f(st, st.species, st.motion)).device
    return (
        kernels = count(x -> !startswith(strip(x), "["), r.name),
        transfers = [
            (strip(x), Int(v)) for (x, v) in zip(r.name, r.size) if startswith(strip(x), "[copy ")
        ],
    )
end
function evaluate(T, n)
    st = init!(build(n, T, CIC(), 3 / 4))
    for _ = 1:3
        step!(st)
    end
    before = snap(st)
    C._ces_scope(st) do
        wide = ARGS == ["--full"]
        methods = (separate!, wide ? long_stencil! : C._cexr_advance!)
        results = map(methods) do f
            for _ = 1:3
                bench(st, f)
            end
            proposed(st)
        end
        @test isequal(results...)
        profiles = map(f -> trace(st, f), methods)
        println((; T, n, profiles))
        @test first(profiles).kernels ==
              last(profiles).kernels + (wide ? 3 : 1) * length(st.species)
        @test first(profiles).transfers == last(profiles).transfers
        samples = (NamedTuple[], NamedTuple[])
        for i = 1:32
            for k in (isodd(i) ? (1, 2) : (2, 1))
                push!(samples[k], bench(st, methods[k]))
            end
        end
        for i = 1:2
            us, host, device = map(k -> median(getproperty.(samples[i], k)), (:us, :host, :device))
            println((; T, n, i, us, host, device, data = samples[i]))
        end
    end
    @test isequal(snap(st), before)
    flush(stdout)
end
@testset "Fused kicks against separate operations" begin
    for T in (Float32, Float64), n in ((64, 64), (16, 16, 16))
        evaluate(T, n)
    end
end
