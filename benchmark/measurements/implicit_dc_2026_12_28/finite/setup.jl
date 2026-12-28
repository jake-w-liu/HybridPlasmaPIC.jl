using HybridPlasmaPIC, MPI, PencilFFTs, PencilArrays, LinearAlgebra, Test, FFTW
ensure_mpi_initialized!()
LinearAlgebra.BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
if !isdefined(@__MODULE__, :RANK)
    const RANK = mpi_comm_rank()
    const COMM = MPI.COMM_WORLD
    const NR = MPI.Comm_size(COMM)
    const H = HybridPlasmaPIC
    const X = Base.get_extension(H, :HybridPlasmaPICPencilFFTSExt)
end
function streaming(T, serial, dim, shift, power; n = (3, 3, 3), layout = (NR, 1), kwargs...)

    w = T(2)^power
    mass = T(2)^(power + 12)
    g = serial ? FourierGrid(n, T.(n)) : distributed_fourier_grid(n, T.(n); process_grid = layout)
    cells = CartesianIndices(n)
    mine = serial ? collect(1:length(cells)) : collect(RANK+1:NR:length(cells))
    ps = [ParticleSet{3,T}(length(mine); q, m = mass) for q in (1, -1)]
    for (j, i) in enumerate(mine)
        I = cells[i]
        coordinate = mod1(I[dim] + shift, 3)
        for p in ps
            for k = 1:3
                p.x[k][j] = I[k] - 1
            end
            p.id[j] = i
            p.weight[j] = coordinate == 2 ? one(T) : w
        end
        ps[1].v[dim][j] = coordinate == 3 ? -1 : 1
    end
    opts = (;
        mobile = [true, false],
        c = 2,
        nonlinear_rtol = 0,
        nonlinear_atol = T(128) * eps(T),
        reduce_turns = true,
        kwargs...,
    )
    st =
        serial ? ImplicitEMPICStepper(g, CIC(), ps; opts...) :
        distributed_implicit_empic(g, ps; opts...)
    init!(st, ps)
    return st, ps
end
