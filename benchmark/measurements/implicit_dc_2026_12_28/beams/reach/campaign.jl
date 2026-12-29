# Launch from the package root with one Julia, FFTW and BLAS thread.
# Supply a writable directory as the only argument.
const d0 = dirname(dirname(@__DIR__))
const out = mkpath(abspath(only(ARGS)))
include(joinpath(d0, "beams", "base.jl"))
include("checks.jl")
const F = Float32
const design = [
    (p, k, kind, s, m, h, e, flip) for p = 11:15 for k = 11:15 for
    kind in (:split, :slow, :splitbias) for s = 0:2 for m in (0.5, 1, 2) for h in (6, 12) for
    e in (4, 6) for flip in (false, true)
]
@assert length(design) == 5400

function setup(i)
    p, k, kind, s, m, h, e, flip = design[i]
    st, ps, dt = varying(F, (3,), p, m, s, kind, h, false, k)
    if flip
        foreach(p -> p.v[1] .*= -1, ps)
        init!(st, ps)
    end
    return st, ps, dt, ldexp(dt, -e)
end

function measure!(io, i, st, ps, h)
    r = independent(st, ps, h)
    @assert all(p -> all(iszero, p.v[2]) && all(iszero, p.v[3]), ps)
    S = max(one(F), maximum(abs, st.fields.E[1]))
    τ = st.controls.atol
    @assert iszero(st.controls.rtol) && τ == 128eps(F)
    limits = map(x -> axial_limits(x, h, S, τ), st.fields.E[1])
    for j in eachindex(limits)
        b = limits[j]
        b === nothing && continue
        @assert b.witnessed
        for (e, q) in ((b.Elo, b.Jhi), (b.Ehi, b.Jlo))
            @assert Q(F(e)) == e && Q(F(q)) == q
            @assert abs(e + Q(h) * q - Q(st.fields.E[1][j])) <= Q(S) * Q(τ)
        end
    end
    fieldfloor = axial_error_floor(limits, r.E1)
    radius = Q(2eps(F))
    box = kinetic_limits(r, radius)
    refK = Q(r.DK)
    @assert !iszero(refK)
    before = state(st, ps)
    status = advance(st, ps, h)
    @assert !st.busy
    row =
        (i, status, Float64(fieldfloor), Float64(box.error / abs(refK)), box.states, Float64(refK))
    if status !== :ok
        @assert isempty(differences(before, state(st, ps)))
        println(io, join(row, ","))
        return status
    end
    a = st.last_report
    @assert a.tolerance == τ && a.scales[2] == S
    @assert max(a.velocity_residual, a.electric_residual, a.magnetic_residual) <= τ
    @assert max(a.continuity, a.gauss, a.magnetic_divergence) <= 256eps(F)
    @assert a.energy_change == sum(a.defects) == a.delta_field + a.delta_kinetic
    @assert a.residual_evaluations == 2 + a.linear_iterations + 2a.newton_iterations + a.backtracks
    @assert a.linear_iterations <= a.newton_iterations * st.controls.max_linear
    @assert a.backtracks <= a.newton_iterations * st.controls.max_backtrack
    for j in eachindex(limits)
        b = limits[j]
        b === nothing && continue
        @assert b.Elo <= Q(st.fields.E[1][j]) <= b.Ehi
        @assert b.Elo <= Q(st.work.z[j+18]) <= b.Ehi
        @assert b.Jlo <= Q(st.fields.J[1][j]) <= b.Jhi
    end
    v1 = vcat([Q.(p.v[1]) for p in ps]...)
    v0 = Q.(r.v0)
    change = v1 .- v0
    ideal = Q.(r.v1) .- v0
    K = dot(Q.(r.weight) .* Q.(r.m), change .* (v1 .+ v0)) / 2
    @assert K == a.delta_kinetic
    err = maximum(abs, change .- ideal)
    if err <= radius
        @assert box.lo <= K <= box.hi && box.error <= abs(K - refK)
    end
    e = maximum(abs, Q.(st.fields.E[1]) .- Q.(r.E1)) / maximum(abs, Q.(r.E1))
    @assert e >= fieldfloor
    wrong = count(change .* ideal .< 0)
    missed = count(iszero.(change) .& (abs.(ideal) .> radius))
    obs = (
        Float64(K),
        Float64(a.particle_work),
        Float64(err / eps(F)),
        Float64(e),
        wrong,
        missed,
        Float64(abs((K - refK) / refK)),
        all(iszero, change),
        a.velocity_residual / eps(F),
    )
    println(io, join((row..., obs...), ","))
    return status
end

function campaign()
    rows = filter(
        s -> startswith(s, "Float32,"),
        readlines(joinpath(d0, "beams", "opening", "r383bscan.txt")),
    )
    @assert length(rows) == 480
    open(joinpath(out, "history.csv"), "w") do io
        for (i, row) in enumerate(rows)
            st, ps, h = loadcase(row)
            measure!(io, i, st, ps, h)
        end
    end
    open(joinpath(out, "wide.csv"), "w") do io
        open(joinpath(out, "openings.csv"), "w") do first
            for i in eachindex(design)
                st, ps, h, t = setup(i)
                # Two continuation steps share each opening. Store its
                # reference once, with the index of the first occurrence.
                status = design[i][7] == 4 ? measure!(first, i, st, ps, h) : advance(st, ps, h)
                status === :ok && measure!(io, i, st, ps, t)
            end
        end
    end
end
include("continuation.jl")
setprecision(BigFloat, 256) do
    @time campaign()
    @time continuations()
end
