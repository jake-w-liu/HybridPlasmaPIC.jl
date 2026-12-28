include("warm.jl")
const package_path = dirname(dirname(pathof(HybridPlasmaPIC)))
const testpath = joinpath(package_path, "test", "device")
function local_group(file, firstword, nextword)
    contents = read(joinpath(testpath, file), String)
    firsti = first(findfirst(firstword, contents))
    lasti = first(findnext(nextword, contents, firsti)) - 1
    return contents[firsti:lasti]
end
const cartfile = "cuda_cartesian.jl"
const facefile = "cuda_cartesian_faces.jl"
include_string(
    Main,
    local_group(
        cartfile,
        "# Diagonal and off-diagonal terms rounded",
        "@testset \"One occupied ion species",
    ),
    "projection",
)
flush(stdout)
include_string(
    Main,
    local_group(
        cartfile,
        "# A cold state has no heat",
        "# Diagonal and off-diagonal terms rounded",
    ),
    "null_trial",
)
flush(stdout)
module Facing
using HybridPlasmaPIC, Test, Serialization
import CUDA
const cu = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
import Main: resident, local_group, facefile
include_string(
    @__MODULE__,
    local_group(facefile, "function ions", "@testset \"One-sided gradient"),
    "helpers",
)
include_string(
    @__MODULE__,
    local_group(
        facefile,
        "# At the origin the two sine profiles",
        "@testset \"Paired differences at",
    ),
    "face",
)
end
flush(stdout)
