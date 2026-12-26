# Run twice with the same directory in independent Julia processes.
# julia --project=<cuda> benchmark/cuda_hybrid_restart.jl write <directory>
# julia --project=<cuda> benchmark/cuda_hybrid_restart.jl read <directory>
using HybridPlasmaPIC
using Serialization: serialize, deserialize
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("A physical NVIDIA device is required")
CUDA.allowscalar(false)

device(a::Array{T,D}) where {D,T} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
function solver(n, T, shape; empty = false)
    D = length(n)
    L = T.(n)
    p = ParticleSet{D,T}(empty ? 0 : 2prod(n))
    if !empty
        p.weight .= T(1 / 2)
        for (i, I) in enumerate(CartesianIndices(n)), j = 1:2
            row = 2i - 2 + j
            for d = 1:D
                p.x[d][row] = I[d] - 1 + T(j) / 4
            end
            p.v[1][row] = T(1 / 32)
            p.v[2][row] = T(-1 / 64)
            p.v[3][row] = T(1 + j / 16) / 64
            p.id[row] = row
            p.tag[row] = j
        end
    end
    ions = ParticleSet{D,T}(
        map(device, p.x),
        map(device, p.v),
        device(p.weight),
        device(p.id),
        device(p.tag),
        p.q,
        p.m,
    )
    B = (
        device(fill(T(1 / 2), n)),
        device(zeros(T, n)),
        device([T(cospi(2 * (I[1] - 1) / n[1]) / 32) for I in CartesianIndices(n)]),
    )
    model = HybridModel(IsothermalElectrons(T(1 / 16)))
    return cuda_hybrid_stepper(n, L, model, ions; shape, dt = T(1 / 128), B)
end

function continuation(mode, dir, n, T, shape)
    raw = joinpath(dir, "d$(length(n)).raw")
    archive = raw * ".archive"
    if mode == "write"
        st = step!(init!(solver(n, T, shape)))
        save_checkpoint(raw, st)
        archive_run(archive, st; rng_seed = 0)
        step!(st; dt = T(1 / 256))
        serialize(raw * ".next", cuda_hybrid_host_snapshot(st))
        println((; mode, n, T, shape, step = st.step))
        return
    end
    expected = deserialize(raw * ".next")
    saved = deserialize(raw)
    for (load!, path) in ((load_checkpoint!, raw), (load_archive!, archive))
        st = solver(n, T, shape; empty = true)
        load!(st, path)
        initial = cuda_hybrid_host_snapshot(st)
        # The reader records its own environment.
        @assert isequal((; initial..., runtime = saved.runtime), saved)
        step!(st; dt = T(1 / 256))
        found = cuda_hybrid_host_snapshot(st)
        @assert (found.time, found.step, found.last_dt, found.velocity_offset) ==
                (expected.time, expected.step, expected.last_dt, expected.velocity_offset)
        a, b = only(found.species), only(expected.species)
        @assert (a.id, a.tag, a.weight) == (b.id, b.tag, b.weight)
        physical(p, f) =
            (p.x..., p.v..., f.n, f.pe, f.ninv, f.B..., f.E..., f.J..., f.ui..., f.gradp...)
        err = maximum(
            map(
                (x, y) -> maximum(abs, x - y),
                physical(a, found.fields),
                physical(b, expected.fields),
            ),
        )
        @assert err <= (T === Float64 ? 2e-10 : 64eps(T))
        println((;
            mode,
            n,
            T,
            shape,
            reader = string(load!),
            err,
            from = saved.runtime.cuda,
            to = initial.runtime.cuda,
        ))
    end
end

length(ARGS) == 2 && first(ARGS) in ("write", "read") || error("expected write|read and directory")
mode, directory = ARGS
if mode == "write"
    ispath(directory) && error("provide a new directory")
    mkpath(directory)
end
for (n, T, shape) in
    (((32,), Float64, CIC()), ((8, 7), Float32, PCS()), ((5, 4, 3), Float64, TSC()))
    continuation(mode, directory, n, T, shape)
end
