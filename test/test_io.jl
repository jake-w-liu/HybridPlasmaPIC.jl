# Aggregate entry point for the restart and publication checks.

include("test_io_hybrid_core.jl")
include("test_io_electrostatic.jl")
include("test_io_electromagnetic.jl")
include("test_io_hall_mhd.jl")
include("test_io_collections.jl")
include("test_io_particle_storage.jl")
include("test_io_clock.jl")
include("test_io_configuration_ownership.jl")
include("test_io_publication.jl")

include("test_io_configuration_serialization.jl")
include("test_io_hybrid_factors.jl")
