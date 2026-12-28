using HybridPlasmaPIC, MPI, PencilArrays, PencilFFTs, SHA, Test, LinearAlgebra, FFTW
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
ensure_mpi_initialized!()
role = popfirst!(ARGS)
empty!(ARGS)
push!(ARGS, "write", joinpath(dirname(@__DIR__), "records"))
hist = joinpath(pwd(), "benchmark/measurements/implicit_history_2026_12_27/pencils.jl")
include_string(@__MODULE__, first(split(read(hist, String), "@testset failfast")), hist)
if root
    println(
        "Julia ",
        VERSION,
        " source=",
        pathof(HybridPlasmaPIC),
        " ranks=",
        ranks,
        " role=",
        role,
    )
end
if role == "oldwrite"
    write_records()
elseif role == "newread" || role == "newcheck"
    st, ref = build(false), build(false)
    load_mpi_checkpoint!(st, first_step)
    load_mpi_checkpoint!(ref, second_step)
    target = joinpath(directory, "updated")
    restored = joinpath(directory, "restored")
    if role == "newread"
        save_mpi_checkpoint(restored, st)
    end
    reread = build(false)
    load_mpi_checkpoint!(reread, restored)
    @testset "Saved boundary" begin
        compare(st, reread, "reloaded"; exact = true)
    end
    step!(st, st.owners, h)
    if role == "newread"
        save_mpi_checkpoint(target, st)
    end
    load_mpi_checkpoint!(reread, target)
    @testset "Updated writer and reader" begin
        compare(st, reread, "updated"; exact = true)
    end
    compare(st, ref, "original against updated"; exact = false)
    @testset "Cross-version continuation" begin
        compare(st, ref, "original against updated"; exact = true)
    end
else
    error("role")
end
