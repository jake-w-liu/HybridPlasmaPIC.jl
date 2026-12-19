#!/usr/bin/env julia

# Run the optional Metal backend tests in a temporary project.
#
# Metal is a weak dependency, so the default `Pkg.test()` environment does not
# install it. This runner keeps the ordinary CPU/CI test target portable while
# giving macOS workstations a reproducible command for extension coverage:
#
#   julia test/run_metal_backend.jl

import Pkg

const TEST_DIR = @__DIR__
const PKG_DIR = dirname(TEST_DIR)

tmp_project = mktempdir(; prefix = "hybridplasmapic-metal-test-")

try
    Pkg.activate(tmp_project)
    # The backend tests require device-only storage so scalar indexing cannot
    # silently fall back to host memory. Metal defaults to unified memory,
    # where scalar indexing is legal; opt into private storage for this run.
    write(
        joinpath(tmp_project, "LocalPreferences.toml"),
        "[Metal]\ndefault_storage = \"private\"\n",
    )
    # Match the accepted dependency exactly; do not test an unreleased main.
    Pkg.add(Pkg.PackageSpec(name = "SpectralOperators", version = "0.1.10"))
    Pkg.develop(Pkg.PackageSpec(path = PKG_DIR))
    Pkg.add(Pkg.PackageSpec(name = "Metal"))
    Pkg.instantiate()

    include(joinpath(TEST_DIR, "test_gpu_backend.jl"))
    include(joinpath(TEST_DIR, "test_metal_uniform_push.jl"))
    include(joinpath(TEST_DIR, "test_ngp_metal_boundaries.jl"))
    include(joinpath(TEST_DIR, "test_metal_hybrid_resistive.jl"))
finally
    rm(tmp_project; force = true, recursive = true)
end
