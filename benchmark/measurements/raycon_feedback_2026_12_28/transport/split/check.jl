using HybridPlasmaPIC, Test, LinearAlgebra, Serialization
@assert VERSION == v"1.13.5" && Threads.nthreads() == 1 && BLAS.get_num_threads() == 1
@assert !haskey(ENV, "PMI_RANK")
@assert startswith(pathof(HybridPlasmaPIC), pwd())
println("A185 run ", VERSION, " ", pathof(HybridPlasmaPIC))
support = joinpath(pwd(), "test/support/TestSupport.jl")
Base.include_string(
    Main,
    replace(
        read(support, String),
        "import MPI" => "",
        "include(\"testset_report.jl\")" => "include(joinpath(pwd(),\"test/support/testset_report.jl\"))",
    ),
    support,
)
files =
    isempty(ARGS) ?
    [
        "raycon/annulus_heating",
        "raycon/raycon",
        "utils/exact_arithmetic",
        "electrons/annulus_rf_heating",
        "models/toroidal_annulus_ion_rf",
        "models/toroidal_annulus_hybrid_restart",
        "raycon/annulus_feedback",
    ] : ARGS
@testset verbose = true "serial annular coupling" begin
    for (i, file) in enumerate(files)
        @testset "$file" begin
            println("BEGIN ", file, " peak RSS ", Sys.maxrss())
            flush(stdout)
            box = Symbol("Box", i)
            result = @timed Base.include(
                @eval(Main, module $box end),
                joinpath(pwd(), "test", file * ".jl"),
            )
            println(
                "END ",
                file,
                " elapsed ",
                result.time,
                " allocation ",
                result.bytes,
                " peak RSS ",
                Sys.maxrss(),
            )
            flush(stdout)
        end
    end
end
