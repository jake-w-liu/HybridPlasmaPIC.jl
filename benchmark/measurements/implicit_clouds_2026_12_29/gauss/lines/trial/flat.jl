using HybridPlasmaPIC, Test, LinearAlgebra, MPI, PencilArrays, PencilFFTs
include(joinpath(pwd(), "test/support/pencil_fields.jl"))
const H = HybridPlasmaPIC
@assert startswith(pathof(H), pwd()) &&
        Threads.nthreads() == BLAS.get_num_threads() == 1 &&
        MPI.Comm_size(MPI.COMM_WORLD) == 2
@assert VERSION >= v"1.13"
function probe(T, n, parallel, component, cycles)
    D = length(n)
    axis = D - 1
    h = T(2)^(-precision(T) - 16)
    ps = ParticleSet{D,T}[]
    beam = component == :J
    cells = CartesianIndices(n)
    if beam
        for q in (1, -1)
            p = ParticleSet{D,T}(RANK == 0 || !parallel ? length(cells) : 0; q, m = 1)
            fill!(p.weight, one(T))
            for i in eachindex(p.weight)
                p.id[i] = i
                for d = 1:D
                    p.x[d][i] = cells[i][d] - 1 + (d == axis ? T(1 / 4) : zero(T))
                end
                if q == 1 && cells[i][D] == 1
                    p.v[axis][i] = T(4608)
                end
            end
            push!(ps, p)
        end
    end
    g = parallel ? distributed_fourier_grid(n, T.(n); process_grid = (2, 1)) : FourierGrid(n, T.(n))
    s =
        parallel ? distributed_implicit_empic(g, ps; n_sub = cycles, c = 2) :
        ImplicitEMPICStepper(g, CIC(), ps; c = 2)
    a = getproperty(s.fields, component)[axis]
    f = parallel ? PencilArrays.global_view(a) : a
    seed(I) = I[D] == 1 ? T(4608) : zero(T)
    if !beam
        for I in CartesianIndices(f)
            f[I] = seed(I)
        end
    end
    init!(s, ps)
    err = try
        step!(s, ps, h * cycles)
        nothing
    catch ex
        sprint(showerror, ex)
    end
    delta = maximum(I -> abs(f[I] - seed(I)), CartesianIndices(f))
    raw = maximum(abs, parent(a) - parent(s.fields.Jraw[axis]))
    if parallel
        delta = MPI.Allreduce(delta, max, MPI.COMM_WORLD)
        raw = MPI.Allreduce(raw, max, MPI.COMM_WORLD)
    end
    if !isempty(ARGS)
        @test err === nothing && s.step[] == 1
        @test iszero(delta) && (!beam || iszero(raw))
    end
    if RANK == 0
        println((;
            parallel,
            n,
            T,
            component,
            cycles,
            h,
            err,
            delta,
            raw = beam ? raw : nothing,
            count = s.step[],
            updates = err === nothing ? s.last_report.newton_iterations : -1,
        ))
        flush(stdout)
    end
end
for parallel in (true, false), T in (Float64, Float32), component in (:E, :B, :J)
    if parallel
        for cycles in (1, 2)
            probe(T, (3, 11, 3), true, component, cycles)
        end
    else
        for n in ((11, 3), (3, 11, 3))
            probe(T, n, false, component, 1)
        end
    end
end
