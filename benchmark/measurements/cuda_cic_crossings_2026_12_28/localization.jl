include("planes.jl")

# For each resolution compare with the same discrete-time oscillator,
# tracking both maxima and averages, including slow sheets near zero.
function moments(D, m, steps)
    a = crossing(D, m; steps)
    phase = 2steps * asin(1 / (2steps))
    amp = sin(phase) / sqrt(1 - 1 / (4steps^2))
    v0 = [speed(j, D, m) for j = 0:m-1]
    ex = abs.(a.x .- amp .* v0) ./ AMPLITUDE
    ev = abs.(a.v .- cos(phase) .* v0) ./ AMPLITUDE
    @test (maximum(ex), maximum(ev)) == (a.mesh_x, a.mesh_v)
    i, j = argmax(ex), argmax(ev)
    rms(z) = sqrt(sum(abs2, z) / m)
    slow = findall(z -> abs(z) < 4 / m, v0)
    @test !isempty(slow)
    return (;
        x = maximum(ex),
        v = maximum(ev),
        xr = rms(ex),
        vr = rms(ev),
        ix = i - 1,
        iv = j - 1,
        xtravel = a.x[i] * m / 8,
        vtravel = a.x[j] * m / 8,
        slow = length(slow),
        vm = maximum(k -> abs(v0[k]), slow),
        slow_x = sum(k -> ex[k]^2, slow) / sum(abs2, ex),
        slow_v = sum(k -> ev[k]^2, slow) / sum(abs2, ev),
    )
end
@testset "Order apart from the oscillator time error" begin
    for D = 1:3, steps in (128, 256, 512)
        prev = nothing
        for m in (256, 512, 1024, 2048, 4096)
            r = moments(D, m, steps)
            vals = (r.x, r.v, r.xr, r.vr)
            p = prev === nothing ? nothing : log2.(prev ./ vals)
            println((; D, steps, m, r..., p))
            prev = vals
        end
        flush(stdout)
    end
end
