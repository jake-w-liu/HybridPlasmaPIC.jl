using HybridPlasmaPIC, MPI, PencilFFTs, PencilArrays, LinearAlgebra, Test, FFTW
ensure_mpi_initialized!()
LinearAlgebra.BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
const RANK = mpi_comm_rank()
const COMM = MPI.COMM_WORLD
const NR = MPI.Comm_size(COMM)
const H = HybridPlasmaPIC
const X = Base.get_extension(H, :HybridPlasmaPICPencilFFTSExt)
function beam(T, serial, dim, shift, power)
    n = (3, 3, 3)
    A = T(2)^power
    g = serial ? FourierGrid(n, T.(n)) : distributed_fourier_grid(n, T.(n); process_grid = (NR, 1))
    ps = ParticleSet{3,T}[]
    st = serial ? ImplicitEMPICStepper(g, CIC(), ps) : distributed_implicit_empic(g, ps)
    E = serial ? st.fields.E[dim] : PencilArrays.global_view(st.fields.E[dim])
    for I in CartesianIndices(E)
        E[I] = (A, one(T), -A)[mod1(I[dim] + shift, 3)]
    end
    seed = copy(parent(st.fields.E[dim]))
    init!(st, ps)
    H._implicit_em_stage!(st, ps, T(1 / 16))
    w = st.work
    cells = length(seed)
    w.z[1:3cells] .= zero(T)
    w.old.E[dim] .= zero(T)
    w.z[(dim+2)*cells+1:(dim+3)*cells] .= vec(seed)
    H._implicit_em_residual!(w.residual, st, w.z, false)
    return (; E = extrema(parent(st.fields.E[dim])), B = extrema(w.endpoint.B[dim]))
end
open(joinpath(@__DIR__, ARGS[1] * "-$RANK.log"), "w") do file
    println(
        file,
        VERSION,
        " ",
        pathof(H),
        " BLAS=",
        BLAS.get_num_threads(),
        " FFTW=",
        FFTW.get_num_threads(),
    )
    flush(file)
    for T in (Float64, Float32),
        serial in (false, true),
        power in (5, precision(T) + 5, exponent(floatmax(T))),
        dim = 1:3,
        shift = 0:2

        serial && RANK != 0 && continue
        try
            v = beam(T, serial, dim, shift, power)
            println(file, (; T, serial, power, dim, shift), " ", v)
            @test maximum(abs.(v.E .- T(1 / 3))) <= 4eps(T)
            @test maximum(abs.(v.B .- T(1 / 3))) <= 4eps(T)
        catch e
            println(file, (; T, serial, power, dim, shift), " FAIL ", sprint(showerror, e))
            @test isnothing(e)
        end
        flush(file)
    end
end
