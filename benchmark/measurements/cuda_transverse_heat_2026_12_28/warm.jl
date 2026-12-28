using HybridPlasmaPIC, LinearAlgebra, Test, Serialization, Statistics
import CUDA
@assert VERSION >= v"1.13" && Threads.nthreads() == 1 && BLAS.get_num_threads() == 1
@assert CUDA.functional() && CUDA.cuFFT.functional()
CUDA.allowscalar(false)
const cu = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
println(
    "Julia ",
    VERSION,
    " CUDA ",
    pkgversion(CUDA),
    " driver ",
    CUDA.driver_version(),
    " runtime ",
    CUDA.runtime_version(),
    " ",
    CUDA.name(CUDA.device()),
    " ",
    pathof(HybridPlasmaPIC),
)
flush(stdout)
resident(a::Array{T,D}) where {D,T} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
resident(ps::ParticleSet{D,T}) where {D,T} = ParticleSet{D,T}(
    map(resident, ps.x),
    map(resident, ps.v),
    resident(ps.weight),
    resident(ps.id),
    resident(ps.tag),
    ps.q,
    ps.m,
)

function cold(T, mode; equal = false, sign = 1, count = 8)
    n = (4, 2)
    L = (T(2π), T(2))
    h = T(2)
    scale = ldexp(T(sign), -32)
    ion = ParticleSet{2,T}(count)
    for i = 1:count
        I = CartesianIndices(n)[i]
        ion.x[1][i] = (I[1] - 1) * (L[1] / 4)
        ion.x[2][i] = I[2] - 1
    end
    fill!(ion.weight, L[1] / 4)
    fill!(ion.v[1], one(T))
    B = map(resident, (zeros(T, n), repeat(T[1, 1, -1, -1], 1, 2) .* scale, zeros(T, n)))
    kwargs = (; κ_parallel = T(1 / 32), κ_perpendicular = equal ? T(1 / 32) : zero(T))
    law =
        mode === :standard ? FieldAlignedConductingElectrons{T}(2; kwargs...) :
        mode === :spitzer ?
        FieldAlignedSpitzerConductingElectrons{T}(
            2;
            kwargs...,
            alpha = 1,
            electron_mass = 1,
            reference_temperature = 1,
        ) :
        FieldAlignedFluxLimitedConductingElectrons{T}(2; kwargs..., alpha = 1, electron_mass = 1)
    return cuda_hybrid_stepper(n, L, HybridModel(law), resident(ion); dt = h, shape = NGP(), B)
end

function face(T; count = 64, axis = 1, flow = false)
    n = (4, 4, 4)
    dx = ntuple(d -> d == axis ? ldexp(one(T), 60) : one(T), 3)
    L = dx .* n
    ion = ParticleSet{3,T}(count)
    for i = 1:count, d = 1:3
        ion.x[d][i] = (CartesianIndices(n)[i][d] - 1) * dx[d]
    end
    fill!(ion.weight, prod(dx))
    flow && foreach(v -> fill!(v, T(1 / 4)), ion.v)
    B = ntuple(d -> resident(ones(T, n)), 3)
    law = FieldAlignedConductingElectrons{T}(2; κ_parallel = 0, κ_perpendicular = 3)
    j, k = mod1(axis + 1, 3), mod1(axis + 2, 3)
    p = T[
        4 + cospi((I[axis] - 1) / 2) + sinpi((I[j] - 1) / 2) - sinpi((I[k] - 1) / 2) for
        I in CartesianIndices(n)
    ]
    return cuda_hybrid_stepper(
        n,
        L,
        HybridModel(law),
        resident(ion);
        dt = T(1 / 64),
        shape = NGP(),
        B,
        pe = resident(p),
        heat_operator = :paired_faces,
    )
end
function heating(st)
    cu._ch_scope(st) do
        a = st.work.adiabatic.rates[1]
        cu._cx_heat!(st, a, st.fields.pe, st.fields.n, st.fields.B)
        return Array(a)
    end
end
function profile(make, name)
    st = init!(make())
    h = eltype(st.fields.n)(1 / 512)
    step!(st; dt = h)
    advance() = (step!(st; dt = h); CUDA.synchronize())
    output() = (cuda_hybrid_host_snapshot(st); CUDA.synchronize())
    path = "tmp/$name-timing"
    save() = (save_checkpoint(path, st); CUDA.synchronize())
    restore() = (load_checkpoint!(st, path); CUDA.synchronize())
    initialize() = (init!(st); CUDA.synchronize())
    for op in (initialize, advance, output, save, restore)
        op()
        GC.gc(false)
        samples = [@timed op() for i = 1:(op === advance ? 7 : 3)]
        println(
            name,
            " ",
            nameof(op),
            " median_us=",
            round(1e6median(a.time for a in samples); digits = 3),
            " median_alloc_B=",
            median(a.bytes for a in samples),
            " maxRSS_B=",
            Sys.maxrss(),
        )
        flush(stdout)
    end
end
