module PartialSpan
using HybridPlasmaPIC, Test
const H = HybridPlasmaPIC
const source = joinpath(ENV["RAYCON_CONTROL"], "src", "raycon", "annulus_heating.jl")
const marker = "function _tah_ray_powered_parent("
const body1 =
    marker * first(split(last(split(read(source, String), marker)), "# With parent indices alone"))
const marker2 = "function _tah_ray_absorption_paths("
const body2 =
    marker2 * first(
        split(last(split(read(source, String), marker2)), "function _tah_ray_absorption_history("),
    )
const earlier = replace(
    body1 * "\n" * body2,
    "_tah_ray_powered_parent" => "_a201_previous_parent",
    "_tah_ray_absorption_paths" => "_a201_previous_paths",
)
include_string(H, earlier, source)
# The parent amplitude left the plasma early. The geometric parent
# extends past the proposed conversion. The amplitude does not.
function pair(stop, birth)
    p = (y = ones(4, 3), sigma = [0.0, 0.5, 1.0], status = :end_of_span, parent = 0)
    c = (y = ones(4, 3), sigma = [birth, (birth + 1) / 2, 1.0], status = :end_of_span, parent = 1)
    d = [0.0 0.1 0.2; 0.0 0.2 0.3; 0.0 0.0 0.0]
    amp = (; sigma = [0.0, stop / 2, stop], p.y, status = :left_domain, dep = d)
    child = (; c.sigma, c.y, c.status, dep = d)
    return (rays = [p, c], amplitude = [amp, child])
end
@testset "Child after parent amplitude exit inside geometry" begin
    x = pair(0.25, 0.5)
    @test length(collect(H._a201_previous_paths(x, 3))) == 2
    @test_throws "after its parent ended" H._tah_ray_absorption_paths(x, 3)
    for birth in (0.125, 0.25, 0.25 + 16eps(0.25))
        @test length(collect(H._tah_ray_absorption_paths(pair(0.25, birth), 3))) == 2
    end
    @test_throws "after its parent ended" H._tah_ray_absorption_paths(
        pair(0.25, 0.25 + 17eps(0.25)),
        3,
    )
end
end
