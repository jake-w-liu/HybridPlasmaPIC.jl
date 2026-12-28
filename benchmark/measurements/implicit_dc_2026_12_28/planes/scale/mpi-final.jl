using Test, HybridPlasmaPIC, FFTW, LinearAlgebra, MPI, PencilFFTs, PencilArrays
ensure_mpi_initialized!()
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
include(joinpath(pwd(), "test/support/TestSupport.jl"))
module Independent
using Test, HybridPlasmaPIC, Main.TestSupport
include(joinpath(pwd(), "test/support/pencil_fields.jl"))
const H = HybridPlasmaPIC
function compare_inputs(st, proj, T)
    g = st.g
    raw = st.fields.Jraw
    gain = T(4)
    old() = EXT._finite_vector_magnitude(raw)
    new() = EXT._pencil_projection_magnitude(raw, g, proj, gain)
    old()
    new()
    x = @timed for _ = 1:1000
        old()
    end
    y = @timed for _ = 1:1000
        new()
    end
    return ((x.time, x.bytes), (y.time, y.bytes))
end
@testset "Transverse pencil scale, all projected blocks" begin
    for T in (Float32, Float64), layout in ((1, 2), (2, 1))
        n = (5, 5, 3)
        g = distributed_fourier_grid(n, T.(n); process_grid = layout)
        empty = ParticleSet{3,T}[]
        large, tiny = floatmax(T) / 4, nextfloat(zero(T))
        st = distributed_implicit_empic(g, empty)
        init!(st, empty)
        f = st.fields
        for mult in (1, 3, 3000, 6000, 32768, 200000)
            a = mult * tiny
            axial = I -> (large, zero(T), -large)[I[3]+1]
            wave = I -> (a, -a, zero(T))[I[3]+1]
            fill_cells!(axial, f.E[3])
            fill_cells!(wave, f.E[1])
            init!(st, empty)
            @test iszero(largest_error(wave, f.E[1]))
            @test all(iszero, parent(f.E[3]))
            H._implicit_em_stage!(st, empty, T(1 / 8))
            w = st.work
            M = length(parent(f.E[3]))
            fill_cells!(axial, f.Jraw[3])
            fill_cells!(wave, f.Jraw[1])
            w.z[3M+1:4M] .= vec(parent(f.Jraw[1]))
            w.z[5M+1:6M] .= vec(parent(f.Jraw[3]))
            H._implicit_em_residual!(w.residual, st, w.z, false)
            @test w.endpoint.B[1] == parent(f.Jraw[1])
            @test all(iszero, w.endpoint.B[3])
            projection = EXT._implicit_pencil_projection(st, map(parent, f.Jraw))
            EXT._pencil_empic_constraint!(
                st,
                f.J,
                f.Jraw,
                f.rho_n,
                f.rho_np1,
                T(1),
                Val(true),
                "J check";
                projection,
            )
            @test iszero(largest_error(wave, f.J[1]))
            @test all(iszero, parent(f.J[3]))
            @test iszero(largest_error(axial, f.Jraw[3]))
            @test iszero(largest_error(wave, f.Jraw[1]))
            if mult == 6000
                result = compare_inputs(st, projection, T)
                RANK == 0 &&
                    println("RESCALED ", (T, layout), " old,new seconds/bytes per 1000 ", result)
                fill!(parent(f.Jraw[3]), T(1))
                projection = EXT._implicit_pencil_projection(st, map(parent, f.Jraw))
                result = compare_inputs(st, projection, T)
                RANK == 0 &&
                    println("ORDINARY ", (T, layout), " old,new seconds/bytes per 1000 ", result)
            end
        end
    end
end
end
flush(stdout)
@testset "P18 two ranks" begin
    mod = @eval(Main, module ParallelCases end)
    Base.include(mod, joinpath(pwd(), "test/mpi/pencil_implicit_empic.jl"))
end
