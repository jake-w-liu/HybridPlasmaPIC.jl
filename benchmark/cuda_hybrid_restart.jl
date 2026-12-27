# Run twice with the same directory in independent Julia processes.
# julia --project=<cuda> benchmark/cuda_hybrid_restart.jl write <directory>
# julia --project=<cuda> benchmark/cuda_hybrid_restart.jl read <directory>
# Append historical to each invocation to restrict the comparison to
# D1 CIC and TSC, including the unprimed state, for previous package trees.
# Append extended to both invocations to also check the evolving pressure
# and charge-weighted drag schemas, including their stored histories.
# Use heat for the isotropic and tensor spectral conduction schemas only.
# Use paired for the corresponding paired-face states, before and after stepping.
# Use power for scaled polytropes with ideal, resistive and mixed Ohm terms.
# Use limited for the harmonic and Spitzer spectral conduction schemas.
# Use cgl for Cartesian algebraic gyrotropic initial and advanced states.
using HybridPlasmaPIC
using Serialization: serialize, deserialize
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("A physical NVIDIA device is required")
CUDA.allowscalar(false)

device(a::Array{T,D}) where {D,T} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
function solver(n, T, shape, family; empty = false)
    D = length(n)
    L = T.(n)
    p = ParticleSet{D,T}(empty ? 0 : 2prod(n))
    scaled = family in (:power, :power_resistive, :power_drag)
    if !empty
        p.weight .= T(1 / 2)
        for (i, I) in enumerate(CartesianIndices(n)), j = 1:2
            row = 2i - 2 + j
            scaled && (p.weight[row] += T(mod(i, 5) / 64))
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
    paired = family in (:scalar_faces, :tensor_faces)
    if paired ||
       family in (:adiabatic, :isotropic, :tensor, :limited, :spitzer, :aligned, :aligned_spitzer)
        closure = if family in (:isotropic, :scalar_faces)
            ConductingElectrons(T(5 / 3); κ = T(1 / 16))
        elseif family in (:tensor, :tensor_faces)
            FieldAlignedConductingElectrons(
                T(5 / 3);
                κ_parallel = T(1 / 8),
                κ_perpendicular = T(1 / 64),
            )
        elseif family in (:limited, :spitzer)
            FluxLimitedConductingElectrons{T}(
                T(5 / 3);
                kappa = T(1 / 8),
                electron_mass = T(1 / 2),
                alpha = T(1 / 16),
                conductivity = family === :limited ? :constant : :spitzer,
                reference_temperature = T(1 / 4),
            )
        elseif family === :aligned
            FieldAlignedFluxLimitedConductingElectrons{T}(
                T(5 / 3);
                κ_parallel = T(1 / 8),
                κ_perpendicular = T(1 / 64),
                electron_mass = T(1 / 2),
                alpha = T(1 / 16),
            )
        elseif family === :aligned_spitzer
            FieldAlignedSpitzerConductingElectrons{T}(
                T(5 / 3);
                κ_parallel = T(1 / 8),
                κ_perpendicular = T(1 / 64),
                electron_mass = T(1 / 2),
                alpha = T(1 / 16),
                reference_temperature = T(1 / 4),
            )
        else
            EvolvingElectrons(T(5 / 3))
        end
        model = HybridModel(closure)
        pe = device([T(1 / 4 + sinpi(2 * (I[D] - 1) / n[D]) / 32) for I in CartesianIndices(n)])
        heat_operator = paired ? :paired_faces : nothing
        return cuda_hybrid_stepper(
            n,
            L,
            model,
            ions;
            shape,
            dt = T(1 / 128),
            B,
            pe,
            NB = 2,
            heat_operator,
        )
    elseif family == :cgl
        model = HybridModel(CGLElectrons(T(1 / 16), T(1 / 32), one(T), T(1 / 2)))
        return cuda_hybrid_stepper(n, L, model, ions; shape, dt = T(1 / 128), B, NB = 2)
    elseif family in (:power, :power_resistive)
        model = HybridModel(
            PolytropicElectrons(T(3 / 32), T(5 / 4), T(5 / 3));
            η = family === :power ? 0.0 : 1 / 64,
        )
        return cuda_hybrid_stepper(
            n,
            L,
            model,
            ions;
            shape,
            dt = T(1 / 128),
            B,
            NB = 2,
            polytropic_power = :scaled,
        )
    elseif family in (:drag, :power_drag)
        v = (p.v[1], p.v[2], -p.v[3])
        second = ParticleSet{D,T}(
            map(device, p.x),
            map(device, v),
            device(p.weight ./ T(2)),
            device(p.id .+ UInt64(length(p.id))),
            device(p.tag .+ UInt32(2)),
            T(2),
            T(5),
        )
        gamma = scaled ? T(4 / 3) : T(2)
        model =
            HybridModel(PolytropicElectrons(T(1 / 16), one(T), gamma); η = 1 / 64, ηH = 1 / 1024)
        return cuda_hybrid_stepper(
            n,
            L,
            model,
            [ions, second];
            shape,
            dt = T(1 / 128),
            B,
            species_drag = :charge_weighted,
            (scaled ? (; polytropic_power = :scaled) : (;))...,
            NB = 2,
        )
    end
    model = HybridModel(IsothermalElectrons(T(1 / 16)))
    return cuda_hybrid_stepper(n, L, model, ions; shape, dt = T(1 / 128), B)
end

function physical(snapshot)
    f = snapshot.fields
    fields = (f.n, f.pe, f.ninv, f.B..., f.E..., f.J..., f.ui..., f.gradp...)
    if haskey(snapshot, :opening)
        a = snapshot.opening
        return (fields..., a.B..., a.pe, a.n, a.ui...)
    elseif haskey(snapshot, :gyrotropic)
        g = snapshot.gyrotropic
        a = g.opening
        tails = Iterators.flatten(get(g, :offsets, ()))
        return (fields..., g.fields.parallel, g.fields.magnitude, a.B..., a.n, a.ui..., tails...)
    elseif haskey(snapshot, :friction)
        a = snapshot.friction
        return (fields..., a.field..., a.parts..., Iterators.flatten(a.slips)...)
    end
    return fields
end
function continuation(mode, dir, n, T, shape, family = :isothermal; first_step = true)
    prefix = family == :isothermal ? "" : string(family, "-")
    raw = joinpath(dir, prefix * "d$(length(n)).raw")
    archive = raw * ".archive"
    if mode == "write"
        st = init!(solver(n, T, shape, family))
        first_step && step!(st)
        save_checkpoint(raw, st)
        archive_run(archive, st; rng_seed = 0)
        step!(st; dt = T(1 / 256))
        serialize(raw * ".next", cuda_hybrid_host_snapshot(st))
        println((; mode, n, T, shape, family, step = st.step))
        return
    end
    expected = deserialize(raw * ".next")
    saved = deserialize(raw)
    for (load!, path) in ((load_checkpoint!, raw), (load_archive!, archive))
        st = solver(n, T, shape, family; empty = true)
        load!(st, path)
        initial = cuda_hybrid_host_snapshot(st)
        # The reader records its own environment.
        @assert initial.primed == first_step
        @assert isequal((; initial..., runtime = saved.runtime), saved)
        step!(st; dt = T(1 / 256))
        found = cuda_hybrid_host_snapshot(st)
        @assert (found.time, found.step, found.last_dt, found.velocity_offset) ==
                (expected.time, expected.step, expected.last_dt, expected.velocity_offset)
        @assert isequal(found.configuration, expected.configuration)
        @assert found.schema === expected.schema
        @assert length(found.species) == length(expected.species)
        diff(x, y) = maximum(abs, x - y)
        err = maximum(map(diff, physical(found), physical(expected)))
        for (a, b) in zip(found.species, expected.species)
            @assert (a.id, a.tag, a.weight, a.q, a.m) == (b.id, b.tag, b.weight, b.q, b.m)
            err = max(err, maximum(map(diff, (a.x..., a.v...), (b.x..., b.v...))))
        end
        @assert err <= (T === Float64 ? 2e-10 : 64eps(T))
        println((;
            mode,
            n,
            T,
            shape,
            family,
            primed = first_step,
            schema = saved.schema,
            reader = string(load!),
            err,
            from = saved.runtime.cuda,
            to = initial.runtime.cuda,
        ))
    end
end

(
    length(ARGS) == 2 || (
        length(ARGS) == 3 &&
        last(ARGS) in ("extended", "historical", "heat", "limited", "cgl", "paired", "power")
    )
) && first(ARGS) in ("write", "read") || error(
    "expected write|read, directory and optional extended, heat, limited, paired, power, cgl or historical",
)
mode, directory = ARGS[1:2]
if mode == "write"
    ispath(directory) && error("provide a new directory")
    mkpath(directory)
end
if length(ARGS) == 3 && last(ARGS) == "power"
    println((; cuda = Base.pkgversion(CUDA), julia = VERSION, gpu = CUDA.name(CUDA.device())))
    for T in (Float32, Float64), first_step in (false, true)
        subdir = joinpath(directory, string(T, first_step ? "-primed" : "-initial"))
        mode == "write" && mkpath(subdir)
        for (n, shape, family) in (
            ((16,), CIC(), :power),
            ((8, 7), TSC(), :power_resistive),
            ((5, 4, 3), PCS(), :power_drag),
        )
            continuation(mode, subdir, n, T, shape, family; first_step)
        end
    end
    exit()
end
if length(ARGS) == 3 && last(ARGS) == "paired"
    println((; cuda = Base.pkgversion(CUDA), julia = VERSION, gpu = CUDA.name(CUDA.device())))
    for T in (Float32, Float64), first_step in (false, true)
        subdir = joinpath(directory, string(T, first_step ? "-primed" : "-initial"))
        mode == "write" && mkpath(subdir)
        for (n, shape) in (((16,), CIC()), ((8, 7), TSC()), ((5, 4, 3), PCS()))
            for family in (:scalar_faces, :tensor_faces)
                continuation(mode, subdir, n, T, shape, family; first_step)
            end
        end
    end
    exit()
end
if length(ARGS) == 3 && last(ARGS) == "cgl"
    println((; cuda = Base.pkgversion(CUDA), julia = VERSION, gpu = CUDA.name(CUDA.device())))
    for T in (Float32, Float64), first_step in (false, true)
        subdir = joinpath(directory, string(T, first_step ? "-primed" : "-initial"))
        mode == "write" && mkdir(subdir)
        for (n, shape) in (((32,), PCS()), ((8, 7), CIC()), ((5, 4, 3), TSC()))
            continuation(mode, subdir, n, T, shape, :cgl; first_step)
        end
    end
    exit()
end
if length(ARGS) == 3 && last(ARGS) == "historical"
    println((; source = pathof(HybridPlasmaPIC), cuda = Base.pkgversion(CUDA), julia = VERSION))
    for shape in (CIC(), TSC()), first_step in (false, true)
        subdir =
            joinpath(directory, string(nameof(typeof(shape)), first_step ? "-primed" : "-initial"))
        mode == "write" && mkdir(subdir)
        continuation(mode, subdir, (32,), Float64, shape; first_step)
    end
    exit()
end
for (n, T, shape) in
    (((32,), Float64, CIC()), ((8, 7), Float32, PCS()), ((5, 4, 3), Float64, TSC()))
    if length(ARGS) == 3 && last(ARGS) in ("heat", "limited")
        families =
            last(ARGS) == "heat" ? (:isotropic, :tensor) :
            (:limited, :spitzer, :aligned, :aligned_spitzer)
        for family in families
            continuation(mode, directory, n, T, length(n) == 1 ? PCS() : shape, family)
        end
        continue
    end
    continuation(mode, directory, n, T, shape)
    if length(ARGS) == 3
        continuation(mode, directory, n, T, shape, :adiabatic)
        continuation(mode, directory, n, T, length(n) == 1 ? PCS() : shape, :drag)
    end
end
