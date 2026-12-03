# Optional native continuation of a FINISHED, unresolved uniform census. The
# original directory is read-only, including its adverse level/stop receipts.
include("census.jl")

const END_Q = 3^7
const EXTRA_CAP = 384

function end_angles(v)
    out = Dict(
        m * ":" * s => v[m][s]["phase"] for m in ("em", "es", "mirror", "delayed") for
        s in ("boundary", "-1", "1")
    )
    for m in ("mirror", "delayed"), s in ("boundary", "-1", "1")
        out[m*"/em:"*s] = angle(cis(out[m*":"*s]) * conj(cis(out["em:"*s])))
    end
    return out
end

function end_coordinate(t, n)
    side = n ÷ 10 * END_Q
    if t < side
        complex(0.024 + (0.075 - 0.024) * (t / side), 0.8)
    elseif t < 5side
        complex(0.075, 0.8 + (1.05 - 0.8) * ((t - side) / (4side)))
    elseif t < 6side
        complex(0.075 + (0.024 - 0.075) * ((t - 5side) / side), 1.05)
    else
        complex(0.024, 1.05 + (0.8 - 1.05) * ((t - 6side) / (4side)))
    end
end

function end_round(ticks, samples)
    angles = [end_angles(samples[t]) for t in ticks]
    integers = Dict{String,Int}()
    peaks = Dict{String,Float64}()
    windows = Dict{String,Vector{Float64}}()
    for k in keys(first(angles))
        v = cis.([a[k] for a in angles])
        arc = angle.(circshift(v, -1) .* conj.(v))
        w = sum(arc) / (2π)
        abs(w - round(w)) < 1e-9 || error("noninteger native winding")
        integers[k] = round(Int, w)
        windows[k] = abs.(arc)
        peaks[k] = maximum(abs, arc)
    end
    worst = maximum(values(peaks))
    scores = reduce((a, b) -> max.(a, b), values(windows))
    hot = findall(>=(π / 3), scores)
    resolved = isempty(hot)
    if resolved
        for (k, p) in peaks
            p > 1e-8 && push!(hot, findfirst(>=(p - 1e-11), windows[k]))
        end
        append!(hot, findall(>=(π / 4), scores))
        isempty(hot) && push!(hot, 1)
        all(integers[m*":boundary"] == 0 for m in ("em", "es", "mirror", "delayed")) ||
            error("resolved nonzero eliminated boundary")
        all(
            integers[m*":"*s] >= 0 for m in ("em", "es", "mirror", "delayed") for s in ("-1", "1")
        ) || error("resolved negative physical count")
        all(
            integers[m*":"*s] - integers["em:"*s] == integers[m*"/em:"*s] for
            m in ("mirror", "delayed") for s in ("boundary", "-1", "1")
        ) || error("resolved ratio disagreement")
    end
    edges = sort(unique([mod1(i + step, length(ticks)) for i in hot for step = -1:1]))
    return (; integers, worst, resolved, edges)
end

function end_snapshot(source, out)
    !ispath(out) || error("extension output must be new")
    target = joinpath(realpath(dirname(abspath(out))), basename(out))
    startswith(target * "/", realpath(source) * "/") &&
        error("extension must not write into uniform source")
    n = count(f -> occursin(r"^node_[1-9]\d*\.toml$", f), readdir(source))
    n in (240, 480, 960) || error("a finished three-level or finer uniform inventory is required")
    lv = trailing_zeros(n ÷ 60)
    has = isfile(joinpath(source, "complete.toml"))
    has || n == 960 || error("uniform source has not finished")
    proof = joinpath(source, "node-sha256.tsv")
    isfile(proof) || (proof = source * ".node-sha256.tsv")
    proof_bytes = read(proof)
    hashes = readlines(IOBuffer(proof_bytes))
    length(hashes) == n || error("missing complete producer byte witness")
    data = Dict{Int,Any}()
    captured = Dict{String,Vector{UInt8}}()
    previous = Dict{String,Int}()
    i = 0
    for lev = 0:lv
        ns = 60 << lev
        ticks = (0:ns-1) .* ((n ÷ ns) * END_Q)
        for (j, t) in enumerate(ticks)
            lev != 0 && isodd(j) && continue # inherited from the coarser mesh
            i += 1
            file = "node_$i.toml"
            bytes = read(joinpath(source, file))
            hashes[i] == "$i\t$(bytes2hex(sha256(bytes)))" || error("source byte mismatch: $file")
            d = TOML.parse(String(copy(bytes)))
            abs(complex(d["lambda"]...) - end_coordinate(t, n)) < 1e-15 ||
                error("misordered uniform node")
            data[t] = census_measurement(d["determinants"])
            captured[file] = bytes
        end
        expected = census_level([data[t] for t in ticks], lev, previous)
        expected["complete"] == (has && lev == lv) || error("not the actual uniform stopping level")
        receipts = has && lev == lv ? ("level_$lev.toml", "complete.toml") : ("level_$lev.toml",)
        for file in receipts
            bytes = read(joinpath(source, file))
            d = TOML.parse(String(copy(bytes)))
            check_census_level(d, expected, file)
            captured[file] = bytes
        end
        previous = expected["integers"]
    end
    if has
        r = end_round(sort(collect(keys(data))), data)
        previous = end_round(collect(0:2END_Q:(n-1)*END_Q), data)
        (!r.resolved || r.integers != previous.integers) ||
            error("original native count already meets independent phase/ratio gates")
    end
    # Only publish validated bytes, and never reread a mutable source after checking it.
    inventory = Set(keys(captured))
    proof == joinpath(source, "node-sha256.tsv") && push!(inventory, "node-sha256.tsv")
    !islink(source) &&
        !islink(proof) &&
        Set(readdir(source)) == inventory &&
        all(f -> !islink(joinpath(source, f)), inventory) ||
        error("unexpected uniform source inventory")
    mkdir(out)
    dst = mkdir(joinpath(out, "uniform"))
    for (file, bytes) in captured
        write(joinpath(dst, file), bytes)
    end
    write(joinpath(dst, "node-sha256.tsv"), proof_bytes)
    return n, data
end

function extend_contour(observe, src, out)
    n, data = end_snapshot(src, out)
    N = n * END_Q
    witness = joinpath(out, "extra-sha256.tsv")
    write(witness, "")
    old = nothing
    for round = 0:7
        ticks = sort(collect(keys(data)))
        r = end_round(ticks, data)
        pass = !isnothing(old) && old.resolved && r.resolved && r.integers == old.integers
        report = Dict(
            "schema" => "native-triadic-census-v1",
            "round" => round,
            "samples" => length(ticks),
            "resolved" => r.resolved,
            "complete" => pass,
            "maximum_phase_increment" => r.worst,
            "integers" => r.integers,
        )
        open(io -> TOML.print(io, report), joinpath(out, "round_$round.toml"), "w")
        if pass
            open(io -> TOML.print(io, report), joinpath(out, "complete.toml"), "w")
            return report
        end
        round < 7 && length(data) - n + 2length(r.edges) <= EXTRA_CAP ||
            error("bounded triadic refinement budget exhausted")
        for i in r.edges
            left = ticks[i]
            right = i == length(ticks) ? N : ticks[i+1]
            width = right - left
            width % 3 == 0 || error("maximum triadic depth reached")
            for t in (left + width ÷ 3, right - width ÷ 3)
                !haskey(data, t) && (t * 960) % N != 0 ||
                    error("duplicate or reserved uniform abscissa")
                z = end_coordinate(t, n)
                row = census_measurement(observe(z))
                data[t] = row
                serial = length(data) - n
                bytes = sprint(
                    io -> TOML.print(
                        io,
                        Dict("lambda" => [real(z), imag(z)], "determinants" => row),
                    ),
                )
                digest = bytes2hex(sha256(bytes))
                write(joinpath(out, "extra_$serial.toml"), bytes)
                open(io -> println(io, serial, '\t', digest), witness, "a")
            end
        end
        old = r
    end
    error("unresolved bounded contour")
end

function extend_main(K, args)
    length(args) == 3 ||
        error("usage: extend_census.jl FROZEN_INPUT FINISHED_UNIFORM_DIR NEW_EXTENSION_DIR")
    input, src, out = args
    abspath(src) != abspath(out) || error("do not write into original run")
    BLAS.set_num_threads(1)
    # Delay geometry construction until a real new physical abscissa is needed.
    evaluate = Ref{Any}(nothing)
    function observe(z)
        isnothing(evaluate[]) && (evaluate[] = census_evaluator(K, input))
        return evaluate[](z)
    end
    extend_contour(observe, src, out)
end

if abspath(PROGRAM_FILE) == @__FILE__
    using HybridPlasmaPIC: TPSOpenKinetics
    extend_main(TPSOpenKinetics, ARGS)
end
