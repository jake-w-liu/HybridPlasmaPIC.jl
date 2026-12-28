using HybridPlasmaPIC, MPI, PencilFFTs, PencilArrays, LinearAlgebra, Test, FFTW
ensure_mpi_initialized!()
LinearAlgebra.BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
const RANK = mpi_comm_rank()
const COMM = MPI.COMM_WORLD
const NR = MPI.Comm_size(COMM)
const H = HybridPlasmaPIC
const X = Base.get_extension(H, :HybridPlasmaPICPencilFFTSExt)
function stream(T, serial, dim, shift, power)
    n = (3, 3, 3)
    w = T(2)^power
    mass = T(2)^(precision(T) + 17)
    g = serial ? FourierGrid(n, T.(n)) : distributed_fourier_grid(n, T.(n); process_grid = (NR, 1))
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
    opts = (
        mobile = [true, false],
        c = 2,
        nonlinear_rtol = 0,
        nonlinear_atol = T(128) * eps(T),
        reduce_turns = true,
    )
    st =
        serial ? ImplicitEMPICStepper(g, CIC(), ps; opts...) :
        distributed_implicit_empic(g, ps; opts...)
    init!(st, ps)
    step!(st, ps, T(6))
    r = implicit_em_diagnostics(st).last_report
    raw = parent(st.fields.Jraw[dim])
    sumr = H._exact_float_sum(vec(raw))
    totalraw = serial ? sumr : sum(MPI.gather(sumr, COMM; root = 0) |> x -> RANK == 0 ? x : [0])
    return (;
        J = extrema(parent(st.fields.J[dim])),
        E = extrema(parent(st.fields.E[dim])),
        totalraw,
        r.electric_residual,
        r.newton_iterations,
        W = Float64(r.current_work),
    )
end
open(joinpath(@__DIR__, ARGS[1] * "-$RANK.log"), "w") do file
    println(
        file,
        VERSION,
        " ",
        pathof(HybridPlasmaPIC),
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
            v = stream(T, serial, dim, shift, power)
            println(file, (; T, serial, power, dim, shift), " ", v)
            @test maximum(abs.(v.J .- T(1 / 3))) <= 4eps(T)
            @test maximum(abs.(v.E .+ 2)) <= 256eps(T)
            @test v.newton_iterations > 0 && v.electric_residual <= 128eps(T)
            @test abs(v.W / 27 + 2) <= 256eps(T)
            RANK == 0 && @test v.totalraw == 9
        catch e
            println(file, (; T, serial, power, dim, shift), " FAIL ", sprint(showerror, e))
            @test isnothing(e)
        end
        flush(file)
    end
end
