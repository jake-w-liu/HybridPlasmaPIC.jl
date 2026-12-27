
# Independent 1D endpoint mass assembly. The continuous magnetic face
# average for the incident wave is sinc(width) times the midpoint value.
# The three policies have the lumped, finest-anchored and paired symbols.
using LinearAlgebra
function planar(n, policy)
    h = 1 / n
    widths = [fill(h, n ÷ 2); fill(h / 2, n)]
    x = cumsum(widths) .- widths
    K = length(widths)
    M = zeros(K, K)
    for (i, w) in enumerate(widths)
        j = mod1(i + 1, K)
        alpha =
            policy == :quadratic ? (1 + 2 * (minimum(widths) / w)^2) / 3 :
            policy == :midpoint ? (1 + (maximum(widths) / w)^2 + (minimum(widths) / w)^2) / 3 : 1
        M[i, i] += w * (1 + alpha) / 4
        M[j, j] += w * (1 + alpha) / 4
        M[i, j] += w * (1 - alpha) / 4
        M[j, i] += w * (1 - alpha) / 4
    end
    electric(t) = cospi.(2 .* (x .- (0.5 - 1 / 32 + t)))
    magnetic(t) = cospi.(2 .* (x .+ widths ./ 2 .- (0.5 - 1 / 32 + t))) .* sinc.(widths)
    T = 1 / 16
    dt = h / 32
    e, b = electric(0), magnetic(0)
    for j = 1:round(Int, T / dt)
        b .-= dt / 2 .* ((circshift(e, -1) .- e) ./ widths)
        e .+= dt .* (M \ (circshift(b, 1) .- b))
        b .-= dt / 2 .* ((circshift(e, -1) .- e) ./ widths)
    end
    normsq(a, b) = dot(a, M * a) + sum(widths .* b .^ 2)
    de = e - electric(T)
    db = b - magnetic(T)
    return sqrt(normsq(de, db) / normsq(electric(T), magnetic(T)))
end
for method in (:yee, :quadratic, :midpoint)
    errs = [planar(n, method) for n in [4, 8, 16, 32, 64]]
    println((; method, errs, ratios = errs[1:end-1] ./ errs[2:end]))
end

records = readlines(joinpath(@__DIR__, "wave.txt"))
for n in (4, 8, 16)
    prefix = "(n = $n, k = 32, s = 1, policy = :single,"
    entry = only(filter(t -> startswith(t, prefix) && occursin("family = :raw", t), records))
    measured = parse(Float64, first(split(last(split(entry, " norm = ")), ",")))
    reference = planar(n, :midpoint)
    @assert abs(reference - measured) < 64eps(Float64)
    println((; n, reference, measured, difference = reference - measured))
end
