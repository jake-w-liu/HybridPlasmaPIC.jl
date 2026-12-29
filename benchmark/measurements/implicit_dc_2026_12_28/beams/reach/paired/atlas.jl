# Classify the original 54 second-step refusals. Start in the package root.
include("../recovery/cases.jl")
include("../frontier.jl")
const F = Float32
const axial = (1, 2, 3, 10, 11, 12)
const rows = filter(
    line -> startswith(line, "Float"),
    readlines(joinpath(d0, "beams", "opening", "r383bscan.txt")),
)

# Every endpoint with this rounded mean deposits the same rho and Jraw.
# Include even the weak markers, independently, and retain all endpoints
# for the kinetic equation. Compute the limits exactly in rational units.
function grouped(old, goal)
    lower = -floor32(-Q(goal) + 2Q(ε))
    upper = floor32(Q(goal) + 2Q(ε))
    @assert abs(Q(prevfloat(lower)) - Q(goal)) > 2Q(ε)
    @assert abs(Q(nextfloat(upper)) - Q(goal)) > 2Q(ε)
    groups = Dict{F,Vector{F}}()
    for v in values_between(lower, upper)
        @assert abs(Q(v) - Q(goal)) <= 2Q(ε)
        mean = F((Q(old) + Q(v)) / 2)
        @assert mean == H._implicit_em_mean(old, v)
        push!(get!(groups, mean, F[]), v)
    end
    return collect(values(groups))
end

function values_between(a, b)
    v = F[]
    while a <= b
        push!(v, a)
        @assert length(v) < 4096
        a = nextfloat(a)
    end
    return v
end

# The exact Ampere row bounds each raw and projected component. The
# projected field depends on the raw vector only through its rounded
# binary64 mean. The extrema over the box therefore occur at its corners.
function feasible_fields(st, z, bound)
    w = st.work
    req = ntuple(i -> Q(w.old.E[1][i]) - Q(w.h) * Q(w.endpoint.J[1][i]), 3)
    low = map(x -> -floor32(-x + bound), req)
    high = map(x -> floor32(x + bound), req)
    any(i -> low[i] > high[i], 1:3) && return nothing
    function project(raw)
        dc = Float64(sum(Q, raw) / 3)
        ans = ntuple(i -> F(dc + real(w.longitudinal.modes[i, 2])), 3)
        z[ar] .= raw
        H._implicit_em_residual!(w.trial_residual, st, z)
        @assert Tuple(w.endpoint.E[1]) == ans
        return ans
    end
    a, b = project(low), project(high)
    # Independent component choices relax the common mean requirement.
    # An empty intersection rules out every represented raw field.
    return ntuple(i -> values_between(max(low[i], a[i]), min(high[i], b[i])), 3)
end

# With the midpoint positions fixed, the native Boris kick depends
# only on the fields. Check every allowed axial component combination
# against every velocity represented by the corresponding mean.
function native_defect(st, endpoints, field)
    w = st.work
    w.endpoint.E[1] .= field
    H._implicit_em_midpoint!(w)
    maximum_defect = 0.0f0
    for s = 2:3
        offset = 3(s - 2)
        old = w.old_species[s]
        mid = w.midpoint_species[s]
        Ep = map(a -> view(a, (offset+1):(offset+3)), w.Ep)
        H._gather_vector!(Ep, w.midpoint.E, mid, st.g, st.shape, Val(:implicit))
        f = H._validated_boris_factor(old)
        z = zero(F)
        for p = 1:3
            v = H._kick_eval(Val(true), old.v[1][p], z, z, Ep[1][p], z, z, z, z, z, f, w.h)[1]
            d = minimum(x -> abs(v - x), endpoints[offset+p])
            maximum_defect = max(maximum_defect, d / w.velocity_scale)
        end
    end
    return maximum_defect
end

function classify(st, ps, h)
    ref = independent(st, ps, h)
    H._implicit_em_stage!(st, ps, h)
    H._implicit_em_ready_constraints!(st)
    w = st.work
    @assert iszero(st.controls.rtol) && st.controls.atol == 128ε
    w.tolerance = st.controls.atol
    @assert all(a -> all(iszero, a), (w.old.E[2:3]..., w.old.B...))
    limits = map(x -> axial_limits(x, h, w.electric_scale, w.tolerance), w.old.E[1])
    floor = axial_error_floor(limits, ref.E1)
    floor > 0 && return (:lattice, Float64(floor), 0, 0, 0, 0, 0, Inf)
    bound = Q(w.electric_scale) * Q(w.tolerance)
    opts = ntuple(i -> grouped(F(ref.v0[3+i]), ref.v1[3+i]), 6)
    z = copy(w.z)
    motions = states = raw = projected = trials = 0
    best = Inf32
    for group in Iterators.product(opts...)
        motions += 1
        states += prod(length, group)
        for i = 1:6
            z[axial[i]] = first(group[i])
        end
        w.longitudinal === nothing || fill!(w.longitudinal.modes, NaN)
        H._implicit_em_residual!(w.trial_residual, st, z)
        @assert w.longitudinal !== nothing && all(isfinite, w.longitudinal.modes)
        fields = feasible_fields(st, z, bound)
        fields === nothing && continue
        raw += 1
        any(isempty, fields) && continue
        projected += 1
        for field in Iterators.product(fields...)
            trials += 1
            best = min(best, native_defect(st, group, field))
        end
    end
    @assert states == prod(v -> sum(length, v), opts)
    status = raw == 0 ? :raw : projected == 0 ? :projected : best > ε ? :velocity : :possible
    return (status, 0.0, states, motions, raw, projected, trials, Float64(best / ε))
end

function audit(dest)
    @assert length(rows) == 496
    records = Dict{Symbol,Int}()
    open(dest, "w") do f
        println(
            f,
            "history,class,field_floor,velocities,means,raw,projection,fields,min_defect_eps",
        )
        for (i, row) in enumerate(rows)
            occursin(",unresolved_line_search,", row) || continue
            @assert startswith(row, "Float32,")
            r = classify(loadcase(row)...)
            records[r[1]] = get(records, r[1], 0) + 1
            println(f, join((i, r...), ","))
            flush(f)
        end
    end
    @show records
    @test sum(values(records)) == 54
    @test records ==
          Dict(:lattice => 24, :raw => 10, :projected => 4, :velocity => 14, :possible => 2)
end

setprecision(BigFloat, 256) do
    @time audit(only(ARGS))
end
