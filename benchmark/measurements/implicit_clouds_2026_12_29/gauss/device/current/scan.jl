include("head.jl")
include("common.jl")
const Spectral = FocusedA214
include("probe.jl")
if "after" in ARGS
    @test scan_result.checked == 2880 && scan_result.passed > 0 && scan_result.worst <= 256
end
