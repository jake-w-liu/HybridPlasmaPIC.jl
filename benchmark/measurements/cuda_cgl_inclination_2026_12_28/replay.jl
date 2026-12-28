include("../cuda_principal_pressure_2026_12_28/setup.jl")
import MPI
@assert !MPI.Initialized() && Threads.nthreads() == BLAS.get_num_threads() == 1
const extreme = first(ARGS) == "extreme"
extreme && popfirst!(ARGS)
operation, directory = ARGS
@assert operation in ("write", "read")
mkpath(directory)
snapshot(st) = cuda_hybrid_host_snapshot(st)

function build(T, mode, compensated, count)
    n = (4, 4)
    ps = ParticleSet{2,T}(count)
    for i = 1:count
        I = CartesianIndices(n)[i]
        for j = 1:2
            ps.x[j][i] = I[j] - 1
        end
        ps.weight[i] = I[1] == 2 ? 2 : 1
    end
    opts = compensated ? (; particle_coordinates = :compensated) : NamedTuple()
    if mode in (:inclined, :axial)
        e = extreme || mode === :axial ? 60 : 16
        tilt = mode === :inclined ? ldexp(one(T), -div(e, 2)) : zero(T)
        B = (ones(T, n), fill(tilt, n), zeros(T, n))
        law = CGLElectrons{T}(ldexp(one(T), e), one(T))
        dt = mode === :inclined ? ldexp(one(T), -e - 2) : T(1 / 64)
    else
        B = (ones(T, n), ones(T, n), ones(T, n))
        k, r = mode === :along ? (1 / 8, 1 / 32) : (1 / 32, 1 / 8)
        law = FieldAlignedConductingElectrons{T}(2; κ_parallel = k, κ_perpendicular = r)
        p = T[1 + sinpi((i + j) / 2) / 16 for i = 0:3, j = 0:3]
        opts = (; opts..., pe = resident(p), heat_operator = :paired_faces)
        dt = T(1 / 128)
    end
    return cuda_hybrid_stepper(
        n,
        T.(n),
        HybridModel(law),
        resident(ps);
        dt,
        shape = NGP(),
        B = map(resident, B),
        opts...,
    )
end

function exercise(T, mode, compensated)
    path = joinpath(directory, "$T-$mode-$compensated")
    cgl = mode in (:axial, :inclined)
    if operation == "write"
        st = step!(init!(build(T, mode, compensated, 16)))
        state = snapshot(st)
        save_checkpoint(path, st)
        archive_run(path * ".run", st; rng_seed = 0)
        @test isequal(deserialize(path), state)
        @test state.step == 1
        println((; mode, T, compensated, state.schema, state.policy))
    else
        saved = deserialize(path)
        # A new snapshot identifies the writer of that snapshot. Check
        # both versions directly and compare all other fields bit for bit.
        @test saved.runtime.cuda in ("6.4.1", "6.6.0")
        provenance = (;
            saved.runtime...,
            cuda = string(pkgversion(CUDA)),
            cufft = string(pkgversion(CUDA.cuFFT)),
        )
        @test saved.runtime.cuda != provenance.cuda || isequal(provenance, saved.runtime)
        state = (; saved..., runtime = provenance)
        function restore(loader, suffix)
            st = build(T, mode, compensated, 1)
            loader(st, path * suffix)
            @test isequal(snapshot(st), state)
            @test isequal(snapshot(step!(st; dt = zero(T))), state)
            @test_throws ArgumentError step!(st; dt = -st.dt)
            @test isequal(snapshot(st), state)
            mktempdir() do dir
                raw = joinpath(dir, "again")
                save_checkpoint(raw, st)
                @test isequal(deserialize(raw), state)
            end
            result = snapshot(step!(st))
            @test result.policy === (cgl ? 3 : 4)
            @test result.step == 2
            return result
        end
        a = restore(load_checkpoint!, "")
        b = restore(load_archive!, ".run")
        @test isequal(a, b)
        println((; mode, T, compensated, state.schema, old = state.policy, new = a.policy))
    end
    flush(stdout)
end
@testset "Continuation from the previous arithmetic" begin
    for (T, compensated) in ((Float32, false), (Float32, true), (Float64, false)),
        mode in (:inclined, :axial, :along, :across)

        exercise(T, mode, compensated)
    end
end
