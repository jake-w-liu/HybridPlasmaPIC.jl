# Optional parts of the package that load together with another package.
using HybridPlasmaPIC, Test, Main.TestSupport
import HDF5
import TOML

@testset "Every declared extension is known by its key" begin
    project = TOML.parsefile(joinpath(pkgdir(HybridPlasmaPIC), "Project.toml"))
    declared = Dict(name => [needs;] for (name, needs) in project["extensions"])
    names = [String(extension_name(Val(key))) for key in supported_extensions()]
    @test sort(names) == sort(collect(keys(declared)))
    for key in supported_extensions()
        needed = String(extension_dependency_name(Val(key)))
        @test needed in declared[String(extension_name(Val(key)))]
    end
end

@testset "An extension is available once its package is loaded" begin
    @test :io in loaded_extensions()
    @test require_extension(Val(:io)) ===
          Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICIOExt)
    @test extension_dependency_module(Val(:io)) === HDF5
    @test !extension_loaded(Val(:cuda))
    check_inputs(
        "load/import CUDA" => () -> require_extension(Val(:cuda)),
        "load/import CUDA" => () -> extension_device_array_type(Val(:cuda)),
        "did not provide disallow_scalar_indexing!" => () -> disallow_scalar_indexing!(Val(:io)),
        "unsupported HybridPlasmaPIC extension rocm" => () -> extension_name(Val(:rocm)),
        "unsupported HybridPlasmaPIC extension rocm" =>
            () -> extension_dependency_name(Val(:rocm)),
    )
end
