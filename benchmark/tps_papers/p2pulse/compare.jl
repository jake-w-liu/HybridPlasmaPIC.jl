# Post hoc only: physical overlap in the common degree-five space. Keep all
# eight amplitude-selected candidates so that a nearest-lambda match is auditable.
include("histories.jl")
function read_blind_profile(path, d, n)
    bytes = Base.checked_mul(d, sizeof(ComplexF64) * 6 * (n ÷ 2))
    return open(path) do stream
        filesize(stream) == bytes || error("incorrect blind DMD profile byte count")
        profile = read!(stream, Array{ComplexF64}(undef, d, n ÷ 2, 6))
        eof(stream) && all(isfinite, profile) || error("invalid blind DMD profile")
        profile
    end
end

function compare(extraction, minus, plus, out)
    md = TOML.parsefile(joinpath(extraction, "extraction.toml"))
    n = md["n"]
    d = md["d"]
    dr = 6
    n === 24 && d isa Int && d >= dr ||
        error("comparison requires coarse open-mode cells and degree-five containment")
    mkdir(out)
    data = split.(readlines(joinpath(extraction, "modes.csv"))[2:end], ',')
    selected = Dict(1 => Dict(), -1 => Dict())
    meta = Dict{String,Any}()
    open(joinpath(out, "overlaps.csv"), "w") do io
        println(
            io,
            "parity,t0,t1,requested,rank,order,gamma,omega,rel_amplitude,dmd_residual,distance,overlap,principal_pick",
        )
        for (p, dir) in ((-1, minus), (1, plus))
            r = TOML.parsefile(joinpath(dir, "mode.toml"))
            λ = complex(r["lambda"]...)
            r["parity"] == p &&
                r["grid"] == "coarse" &&
                !r["electrostatic"] &&
                r["r_X"] == 0 &&
                r["tau_X"] == 0 &&
                startswith(r["producer"], "Native Julia geometry") &&
                isfinite(λ) &&
                real(λ) > 0 &&
                0 <= r["full_action_residual"] < 1e-8 || error("not a checked native open root")
            fp = joinpath(dir, "field.bin")
            raw = open(fp) do stream
                parse.(Int, split(readline(stream))) == [5 * n * dr, 1] ||
                    error("wrong open-field ABI")
                a = read!(stream, zeros(ComplexF64, dr, n, 5))
                eof(stream) || error("trailing open-field bytes")
                a
            end
            six = cat(
                raw[:, :, 1:3],
                reshape((-im * md["ky"] / λ) .* raw[:, :, 3], dr, n, 1),
                raw[:, :, 4:5];
                dims = 3,
            )
            ref = vec(P.fold(vec(six), n, dr, p))
            0 < norm(ref) < Inf || error("invalid native open field")
            ref ./= norm(ref)
            meta["p$p"] = Dict(
                "open_directory" => abspath(dir),
                "field_sha256" => open(s -> bytes2hex(sha256(s)), fp),
                "mode_sha256" => open(s -> bytes2hex(sha256(s)), joinpath(dir, "mode.toml")),
                "lambda" => r["lambda"],
                "producer" => r["producer"],
            )
            for window in (150, 200, 250, 300), rank in (20, 30, 40, 60, 80)
                candidates = filter(
                    v ->
                        parse(Int, v[1]) == p &&
                            parse(Float64, v[3]) - parse(Float64, v[2]) == window &&
                            parse(Int, v[4]) == rank,
                    data,
                )
                # This published comparison is among the eight blind candidates,
                # not a nearest-pole search on a truncated or reordered subset.
                [parse(Int, v[8]) for v in candidates] == 1:8 && all(v -> parse(Float64, v[3]) == md["tmax"], candidates) ||
                    error("incomplete blind candidates for p=$p window=$window rank=$rank")
                exps = [complex(parse(Float64, v[9]), parse(Float64, v[10])) for v in candidates]
                all(z -> isfinite(z) && imag(z) > 0, exps) || error("invalid DMD candidates")
                best = argmin(abs.(exps .- λ))
                selected[p][(window, rank)] = exps[best]
                for (j, v) in enumerate(candidates)
                    observed = read_blind_profile(joinpath(extraction, v[end]), d, n)
                    common = vec(observed[1:dr, :, :])
                    scale = norm(common)
                    0 < scale < Inf || error("zero or nonfinite common DMD profile")
                    ov = dot(ref, common) / scale
                    isfinite(ov) || error("nonfinite DMD overlap")
                    println(
                        io,
                        join(
                            (
                                p,
                                v[2],
                                v[3],
                                rank,
                                v[5],
                                v[8],
                                v[9],
                                v[10],
                                v[13],
                                v[14],
                                abs(exps[j] - λ),
                                abs(ov),
                                j == best,
                            ),
                            ',',
                        ),
                    )
                    if j == best && window == 300 && rank == 40
                        iszero(ov) && error("orthogonal principal mode cannot be phase-aligned")
                        aligned = observed .* (conj(ov) / abs(ov) / scale)
                        open(s -> write(s, aligned), joinpath(out, "pulse_folded_p$p.c128"), "w")
                        open(s -> write(s, ref), joinpath(out, "open_folded_p$p.c128"), "w")
                        println(
                            "MATCH $p λ_open=$λ λ_pulse=$(exps[j]) overlap=$(abs(ov)) amplitude_order=$j",
                        )
                    end
                end
            end
        end
    end
    open(joinpath(out, "gaps.csv"), "w") do io
        println(io, "window,rank,gamma_plus_minus")
        for k in sort!(collect(keys(selected[1])))
            println(io, join((k..., real(selected[1][k] - selected[-1][k])), ','))
        end
    end
    open(io -> TOML.print(io, meta), joinpath(out, "provenance.toml"), "w")
end
if abspath(PROGRAM_FILE) == @__FILE__
    compare(ARGS...)
end
