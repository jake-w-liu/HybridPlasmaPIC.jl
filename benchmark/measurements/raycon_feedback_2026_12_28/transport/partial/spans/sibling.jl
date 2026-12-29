using Test, HybridPlasmaPIC
const H = HybridPlasmaPIC
const R = H.Raycon
const P = R.cmod_parameters()
const M = ToroidalAnnulusGrid((3, 5, 3); R0 = 2, r_inner = 1 / 4, r_outer = 1 / 2, T = Float64)
g(times, p = 0; status = :end_of_span) =
    (; parent = p, sigma = times, status, y = repeat([2.35, 0.0, 0.0, 0.0], 1, length(times)))
w(ray; status = ray.status, power = false) =
    (; ray.sigma, ray.y, status, dep = [0.0 0.1; 0.0 0.0; 0.0 0.0])
function input(root, rest...)
    r = Any[root, rest...]
    return (rays = r, amplitude = map(w, r))
end
observe(t) = raycon_annulus_heating(M, P, t; electron_species = 1, electron_power = 1)
@testset "A203 span boundaries, missing ancestors, independent roots" begin
    a = g([0.0, 2.0])
    b = g([0.5, 2.0], 1)
    edge = g([0.0, 1.5], 0; status = :left_domain)
    short = g([0.3, 1.0], 1)
    @test observe(input(a, b)).annulus_power == 1
    @test observe(input(a, g([0.5, prevfloat(2.0, 64)], 1))).annulus_power == 1
    @test_throws "end of span" observe(input(a, g([0.5, prevfloat(2.0, 65)], 1)))
    @test_throws "end of span" observe(input(a, short))
    @test observe(input(edge, b)).annulus_power == 1
    @test_throws "end of span" observe(input(edge, short))
    @test_throws "end of span" observe(input(edge, g([0.1, 1.7], 1), b))
    @test_throws "end of span" observe(input(a, b, g([0.6, 1.8], 2)))
    @test_throws "end of span" observe(input(g([0.0, 1.6]), g([0.5, 1.6], 1), g([0.6, 2.0], 2)))
    @test observe(input(a, b, (; short.status, short.sigma, short.y))).annulus_power == 1
    # Two unpowered descendants. The intermediate geometric history is absent.
    # A child before the known ancestor absorption cannot be unpowered yet.
    start = g([0.0, 0.9])
    stopped = w(start; status = :absorbed)
    dark = (; status = :parent_absorbed)
    dead = (; status = :parent_absorbed, parent = 1)
    link(t) = (rays = Any[a, dead, g([t, 2.0], 2)], amplitude = Any[stopped, dark, dark])
    @test observe(link(1.5)).annulus_power == 1
    @test_throws "before parent absorption" observe(link(0.8))
end
