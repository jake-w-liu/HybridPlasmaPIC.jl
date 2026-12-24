# Recorded random numbers, from which the tests repeat a collision with its published formula.
using LinearAlgebra, Random
const H = HybridPlasmaPIC

# The first draws can be chosen, such as `:uniform => 0.5`. Particles are not shuffled.
struct Draws <: AbstractRNG
    chosen::Vector{Pair{Symbol,Float64}}
    source::Xoshiro
    record::Vector{Pair{Symbol,Float64}}
    Draws(chosen...; seed = 1) = new([chosen...], Xoshiro(seed), [])
end
function draw!(rng, kind, value)
    isempty(rng.chosen) || (value = oftype(value, last(popfirst!(rng.chosen))))
    push!(rng.record, kind => value)
    return value
end
for T in (Float32, Float64)
    @eval Random.rand(rng::Draws, ::Type{$T}) = draw!(rng, :uniform, rand(rng.source, $T))
    @eval Random.randn(rng::Draws, ::Type{$T}) = draw!(rng, :normal, randn(rng.source, $T))
end
Random.rand(::Draws, range::UnitRange{Int}) = last(range)
Random.randperm(::Draws, n::Int) = collect(1:n)
Random.shuffle!(::Draws, index::AbstractVector) = index

# Repeat the draws in their order. A draw of another kind shows a different decision.
struct Replay
    left::Vector{Pair{Symbol,Float64}}
end
Replay(rng::Draws) = Replay(copy(rng.record))
function (replay::Replay)(kind)
    used, value = popfirst!(replay.left)
    used === kind || error("the source drew a $used number where the formula needs a $kind one")
    return big(value)
end

wide(f) = setprecision(f, BigFloat, 1200)
velocities(ps) = [[big(v[p]) for v in ps.v] for p in eachindex(ps.weight)]

# The largest error in units of the last digit, relative to the largest number of all or, with
# `each`, relative to every number itself.
function worst(ps::ParticleSet{D,T}, exact; each = false) where {D,T}
    scale = maximum(v -> maximum(abs, v), exact)
    return maximum(eachindex(exact)) do p
        maximum(1:3) do c
            reference = each ? abs(exact[p][c]) : scale
            error = abs(ps.v[c][p] - exact[p][c])
            iszero(error) ? 0.0 : Float64(error / reference / eps(T))
        end
    end
end

particles(T, v::Vector{<:Number}...; options...) = particles(T, [v...]; options...)
function particles(::Type{T}, v::Vector{<:Vector}; weight = 1, q = 1, m = 1) where {T}
    ps = ParticleSet{1,T}(length(v); q, m)
    foreach(c -> ps.v[c] .= getindex.(v, c), 1:3)
    foreach(x -> fill!(x, 1 / 4), ps.x)
    ps.weight .= weight
    return ps
end

"A failed operation must name its reason and leave the particles as they were."
function check_unchanged(cases::Pair...)
    for (message, (operation, species...)) in cases
        before = contents(species...)
        @test_throws message operation(species...)
        @test isequal(contents(species...), before)
    end
end

# The law of Takizuka and Abe. The tangent of half the angle is normal with this variance. When
# that exceeds one, all directions are equally likely. In the law with the exact mean, the squared
# cosine of half the angle is a uniform number to the power tanh(variance). The partner of a
# heavier marker accepts always, and the heavier one with the ratio of the weights.
function scatter!((va, vb), (ma, mb), (wa, wb), variance, draw; angle_law = :takizuka_abe)
    g = va - vb
    speed, radius = norm(g), hypot(g[1], g[2])
    iszero(speed) && return
    if angle_law === :exact_mean
        # `expm1` keeps the digits of a tiny angle.
        tangent = sqrt(expm1(-tanh(variance) * log1p(-draw(:uniform))))
        cosine, sine = (1 - tangent^2) / (1 + tangent^2), 2tangent / (1 + tangent^2)
    elseif variance > 1
        cosine = 2draw(:uniform) - 1
        sine = sqrt(1 - cosine^2)
    else
        tangent = sqrt(variance) * draw(:normal)
        cosine, sine = (1 - tangent^2) / (1 + tangent^2), 2tangent / (1 + tangent^2)
    end
    angle = 2 * big(pi) * draw(:uniform)
    along, across = [g[1] * g[3], g[2] * g[3], -radius^2] / speed, [-g[2], g[1], 0]
    side = cos(angle) * along + sin(angle) * across
    side = iszero(radius) ? [cos(angle), sin(angle), 0] : side / radius
    change = (cosine - 1) * g + speed * sine * side
    accepted = map(w -> wa == wb || draw(:uniform) < w / max(wa, wb), (big(wb), big(wa)))
    accepted[1] && (va .+= mb / (ma + mb) * change)
    accepted[2] && (vb .-= ma / (ma + mb) * change)
end
