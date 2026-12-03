# New native contour *experiment*, initialized from a frozen, measured base
# mesh (never a completed uniform census). Only its Julia workers evaluate
# physical operators. This process has no archive/reference argument.
using TOML, SHA
include("census_measurements.jl")
const AQ = 3^9
const PERIOD = 60AQ
const ABS_COLS =
    [m * ":" * s for m in ("em", "es", "mirror", "delayed") for s in ("boundary", "-1", "1")]
const RAT_COLS = [m * "/em:" * s for m in ("mirror", "delayed") for s in ("boundary", "-1", "1")]
const ALL_COLS = vcat(ABS_COLS, RAT_COLS)

function coord_z(t)
    d = 6AQ
    t < d && return complex(0.024 + (0.075 - 0.024) * (t / d), 0.8)
    t < 5d && return complex(0.075, 0.8 + (1.05 - 0.8) * ((t - d) / (4d)))
    t < 6d && return complex(0.075 + (0.024 - 0.075) * ((t - 5d) / d), 1.05)
    return complex(0.024, 1.05 + (0.8 - 1.05) * ((t - 6d) / (4d)))
end

function coord_cols(raw)
    v = Dict(
        k => (raw[m][s]["phase"], raw[m][s]["logabs"]) for
        m in ("em", "es", "mirror", "delayed") for s in ("boundary", "-1", "1") for
        k in (m * ":" * s,)
    )
    for m in ("mirror", "delayed"), s in ("boundary", "-1", "1")
        b, x = v[m*":"*s]
        a, y = v["em:"*s]
        v[m*"/em:"*s] = (angle(cis(b) * conj(cis(a))), x - y)
    end
    all(t -> all(isfinite, t), values(v)) || error("nonfinite contour column")
    return v
end

function coord_binary(file, t, receipt)
    data = read(file)
    receipt == "$t\t$(bytes2hex(sha256(data)))" || error("unwitnessed adaptive binary: $t")
    length(data) == 352 || error("truncated or extra binary response: $file")
    io = IOBuffer(data)
    String(read(io, 8)) == "TPSACN01" && read(io, Int64) == t || error("misbound binary response")
    z = complex(read(io, Float64), read(io, Float64))
    abs(z - coord_z(t)) < 8e-16 || error("wrong physical coordinate")
    raw = Dict()
    for m in ("em", "es", "mirror", "delayed")
        row = Dict()
        for s in ("boundary", "-1", "1")
            p = read(io, Float64)
            x = read(io, Float64)
            abs(p) <= π + 2e-15 && isfinite(x) || error("bad physical determinant")
            row[s] = Dict("phase" => p, "logabs" => x)
            if s != "boundary"
                a = read(io, Float64)
                b = read(io, Float64)
                0 <= a < 1e-9 && 0 <= b < 1e-9 || error("failed independent matrix/action/parity")
            end
        end
        raw[m] = row
    end
    eof(io) || error("binary response tail")
    return coord_cols(raw)
end

function coord_mesh(xs, values, prior)
    N = length(xs)
    inds = Dict(x => i for (i, x) in enumerate(xs))
    winding = Dict{String,Int}()
    maxima = Dict{String,Float64}()
    angle_error = 0.0
    arcs = Dict{String,Vector{Float64}}()
    logs = Dict{String,Vector{Float64}}()
    for k in ALL_COLS
        u = cis.([values[t][k][1] for t in xs])
        a = angle.(circshift(u, -1) .* conj.(u))
        turns = sum(a) / (2π)
        winding[k] = round(Int, turns)
        angle_error = max(angle_error, abs(turns - winding[k]))
        arcs[k] = a
        maxima[k] = maximum(abs, a)
        logs[k] = [values[t][k][2] for t in xs]
    end
    angle_error < 1e-9 || error("noninteger CCW winding")
    hot = Set(i for i in eachindex(xs) if any(abs(arcs[k][i]) >= π / 3 for k in ALL_COLS))
    alias = 0
    for m in ("mirror", "delayed"), s in ("boundary", "-1", "1"), i in eachindex(xs)
        turns = (arcs[m*":"*s][i] - arcs["em:"*s][i] - arcs[m*"/em:"*s][i]) / (2π)
        q = round(Int, turns)
        abs(q - turns) < 1e-10 || error("unclosed local quotient phase")
        if q != 0
            push!(hot, i)
            alias += 1
        end
    end
    hidden = 0
    hazards = 0
    max_cancel = 0.0
    max_logbend = 0.0
    refined = 0
    if !isnothing(prior)
        for pi in eachindex(prior)
            left = prior[pi]
            right = pi == length(prior) ? PERIOD : prior[pi+1]
            i = inds[left]
            j = right == PERIOD ? N + 1 : inds[right]
            j - i == 1 && continue
            refined += 1
            j - i == 3 && xs[i+1] - left == xs[i+2] - xs[i+1] == right - xs[i+2] ||
                error("non-triadic parent/child relation")
            for k in ALL_COLS
                child = view(arcs[k], i:i+2)
                parent =
                    angle(cis(values[mod(right, PERIOD)][k][1]) * conj(cis(values[left][k][1])))
                h = (sum(child) - parent) / (2π)
                q = round(Int, h)
                abs(q - h) < 1e-10 || error("open parent/child phase")
                l0 = logs[k][i]
                l3 = logs[k][mod1(j, N)]
                bend = max(abs(logs[k][i+1] - (2l0 + l3) / 3), abs(logs[k][i+2] - (l0 + 2l3) / 3))
                cancel = sum(abs, child) - abs(sum(child))
                max_cancel = max(max_cancel, cancel)
                max_logbend = max(max_logbend, bend)
                if q != 0 || cancel >= π / 3 || bend >= log(3.0)
                    union!(hot, i:i+2)
                    hazards += 1
                    hidden += abs(q)
                end
            end
        end
    end
    phase_resolved = maximum(Base.values(maxima)) < π / 3 && alias == 0 && hazards == 0
    if phase_resolved
        all(winding[m*":boundary"] == 0 for m in ("em", "es", "mirror", "delayed")) ||
            error("resolved nonzero eliminated boundary count")
        all(winding[k] >= 0 for k in ABS_COLS) || error("resolved negative physical count")
        all(
            winding[m*":"*s] - winding["em:"*s] == winding[m*"/em:"*s] for
            m in ("mirror", "delayed") for s in ("boundary", "-1", "1")
        ) || error("controlled/open count disagreement")
    end
    edges = Set{Int}()
    if isnothing(prior)
        union!(edges, eachindex(xs))
        policy = "forced-global-trisection"
    elseif !isempty(hot)
        for i in hot, off = -1:1
            push!(edges, mod1(i + off, N))
        end
        policy = "hazards-and-neighbours"
    else
        # Confirm every column's largest rotation and minimum log magnitude;
        # also calibrate low-arc locations on all four sides independent of data.
        for k in ALL_COLS
            if maxima[k] > 1e-8
                i = findfirst(a -> abs(a) >= maxima[k] - 1e-11, arcs[k])
                for off = -1:1
                    push!(edges, mod1(i + off, N))
                end
            end
            if maximum(logs[k]) - minimum(logs[k]) > 1e-8
                i = findfirst(<=(minimum(logs[k]) + 1e-11), logs[k])
                push!(edges, i, mod1(i - 1, N))
            end
        end
        for t in (2AQ, 15AQ, 24AQ, 33AQ, 45AQ, 56AQ)
            push!(edges, searchsortedlast(xs, t))
        end
        policy = "all-column-extrema-and-fixed-calibration"
    end
    return (;
        winding,
        maxima,
        angle_error,
        alias,
        hidden,
        hazards,
        max_cancel,
        max_logbend,
        refined,
        phase_resolved,
        policy,
        edges = sort(collect(edges)),
    )
end

function coord_new_ticks(xs, edges)
    out = Int[]
    for i in edges
        l = xs[i]
        r = i == length(xs) ? PERIOD : xs[i+1]
        w = r - l
        w > 0 && w % 3 == 0 || error("maximum depth reached")
        append!(out, (l + w ÷ 3, r - w ÷ 3))
    end
    issorted(out) && allunique(out) && all(t -> (960t) % PERIOD != 0, out) ||
        error("duplicate/reserved abscissa")
    return out
end

function coord_publish(file, text)
    if isfile(file)
        read(file, String) == text || error("existing immutable artifact differs: $file")
        return
    end
    tmp = file * ".partial"
    write(tmp, text)
    mv(tmp, file)
end

function coord_main(root; poll = 3.0)
    Base.ENDIAN_BOM == 0x04030201 || error("binary response reader requires a little-endian host")
    # Claim one NEW coordinator. A duplicate caller must not edit or stop an
    # experiment owned by another coordinator. Failed runs are evidence too.
    rd = mkdir(joinpath(root, "rounds"))
    try
        return coord_run(root, rd, poll)
    catch
        coord_publish(joinpath(root, "halt"), "refused\n")
        rethrow()
    end
end

function coord_base(base)
    names = union(Set(["level_0.toml", "node-sha256.tsv"]), ("node_$i.toml" for i = 1:60))
    !islink(base) && Set(readdir(base)) == names && all(f -> !islink(joinpath(base, f)), names) ||
        error("incomplete or unexpected adaptive base inventory")
    proof = readlines(joinpath(base, "node-sha256.tsv"))
    length(proof) == 60 || error("incomplete base witness")
    values = Dict{Int,Any}()
    rows = map(1:60) do i
        t = (i - 1) * AQ
        bytes = read(joinpath(base, "node_$i.toml"))
        proof[i] == "$i\t$(bytes2hex(sha256(bytes)))" || error("unwitnessed adaptive base: $i")
        d = TOML.parse(String(bytes))
        abs(complex(d["lambda"]...) - coord_z(t)) < 8e-16 || error("bad frozen base")
        row = census_measurement(d["determinants"])
        values[t] = coord_cols(row)
        return row
    end
    check_census_level(
        TOML.parsefile(joinpath(base, "level_0.toml")),
        census_level(rows, 0, nothing),
        "level_0.toml",
    )
    return values
end

function coord_run(root, rd, poll)
    values = coord_base(joinpath(root, "base"))
    prior = nothing
    previous = nothing
    received = [0, 0]
    for round = 0:10
        xs = sort(collect(keys(values)))
        a = coord_mesh(xs, values, prior)
        pass =
            round >= 2 &&
            a.phase_resolved &&
            previous.phase_resolved &&
            a.winding == previous.winding
        report = Dict(
            "schema" => "p2modes.independent-calibrated-adaptive.v1",
            "round" => round,
            "samples" => length(xs),
            "complete" => pass,
            "resolved" => a.phase_resolved,
            "integer" => a.winding,
            "max_arc_rad" => a.maxima,
            "maximum_turn_closure" => a.angle_error,
            "local_quotient_alias_cells" => a.alias,
            "absolute_hidden_turns" => a.hidden,
            "parent_column_hazards" => a.hazards,
            "maximum_backtrack_rad" => a.max_cancel,
            "maximum_log_magnitude_bend" => a.max_logbend,
            "measured_subdivided_edges" => a.refined,
            "next_policy" => pass ? "stop-after-resolved-confirmation" : a.policy,
        )
        text = sprint(io -> TOML.print(io, report; sorted = true))
        coord_publish(joinpath(rd, "round_$round.toml"), text)
        if pass
            coord_publish(joinpath(root, "adaptive-endpoint.toml"), text)
            coord_publish(joinpath(root, "halt"), "complete\n")
            return report
        end
        ticks = coord_new_ticks(xs, a.edges)
        length(values) - 60 + length(ticks) <= 768 && round < 10 ||
            error("bounded independent adaptive budget exhausted")
        plan = join(["$t\n" for t in ticks])
        pf = joinpath(root, "plans", "plan_$round.txt")
        coord_publish(pf, plan)
        println(
            "round=$round samples=$(length(xs)) next=$(length(ticks)) policy=$(a.policy) peak=$(maximum(Base.values(a.maxima))) hidden=$(a.hidden) cancellation=$(a.max_cancel) logbend=$(a.max_logbend)",
        )
        flush(stdout)
        for lane = 1:2
            done = joinpath(root, "lane_$lane", "done_$round.sha256")
            while !isfile(done)
                any(i -> isfile(joinpath(root, "lane_$i", "failed")), 1:2) &&
                    error("failed physical worker")
                sleep(poll)
            end
            strip(read(done, String)) == bytes2hex(sha256(plan)) || error("wrong lane plan receipt")
        end
        proofs = [readlines(joinpath(root, "lane_$lane", "points-sha256.tsv")) for lane = 1:2]
        for t in ticks
            haskey(values, t) && error("duplicate tick")
            lane = 1 + t % 2
            received[lane] += 1
            received[lane] <= length(proofs[lane]) || error("incomplete lane witness")
            values[t] = coord_binary(
                joinpath(root, "lane_$lane", "p_$t.bin"),
                t,
                proofs[lane][received[lane]],
            )
        end
        prior = xs
        previous = a
    end
    error("no completed independent adaptive contour")
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("usage: adaptive_coordinator.jl NEW_BASELEVEL_EXPERIMENT")
    coord_main(only(ARGS))
end
