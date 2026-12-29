using Test, HybridPlasmaPIC, LinearAlgebra
const H = HybridPlasmaPIC
@assert VERSION == v"1.13.5" && Threads.nthreads() == BLAS.get_num_threads() == 1
const unmodified =
    read(joinpath(ENV["RAYCON_CONTROL"], "src", "raycon", "annulus_heating.jl"), String)
const begin_call = "function _tah_ray_absorption_paths("
const end_call = "function _tah_ray_absorption_history("
const original =
    "function _a203_original_paths(" * first(split(last(split(unmodified, begin_call)), end_call))
Base.include_string(H, original, "earlier.jl")
function profiles()
    n = 64
    times = collect(range(0.0, 1.0, length = n))
    root =
        (parent = 0, sigma = times, y = repeat([2.35, 0.0, 0.0, 0.0], 1, n), status = :end_of_span)
    wave = (; root.sigma, root.y, root.status, dep = zeros(3, n), lnP = -times)
    rays = [root]
    amplitude = [wave]
    for i = 2:12
        t = collect(range(0.05i, 1.0, length = n))
        push!(rays, (; root..., parent = i - 1, sigma = t))
        push!(amplitude, (; wave..., sigma = t, lnP = -i .- t))
    end
    return (; rays, amplitude)
end
function compare(test, f, n)
    z = 0
    elapsed = @timed for i = 1:n
        for live in f(test, 3)
            z += length(live.sigma)
        end
    end
    @test z == n * sum(w -> length(w.sigma), test.amplitude)
    return (; elapsed.time, elapsed.bytes)
end
@testset "Standalone input validation costs" begin
    p = profiles()
    for n in (2, 12)
        case = (rays = p.rays[1:n], amplitude = p.amplitude[1:n])
        runs = (H._a203_original_paths, H._tah_ray_absorption_paths)
        for f in runs
            compare(case, f, 2)
        end
        for j = 1:3, f in (iseven(j) ? reverse(runs) : runs)
            println((; n, j, f, result = compare(case, f, 2048)))
        end
    end
end
