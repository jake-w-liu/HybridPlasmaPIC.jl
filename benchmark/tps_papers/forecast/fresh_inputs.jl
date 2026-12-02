# Only producer receipts, run metadata and the selected native histograms cross this boundary.
using Printf: @sprintf
using SHA: sha256

const FAST_NPZ = "67c826f259e91fe7387b04ed878120f038adcc0a9b9e0313b0bf3258aea0e941"
const FAST_JSON = "48da534e3ade929e55c5e35127a32306fb76e56aef5b51069e772399509cb94c"
# Sorted physical fields of the pinned fast metadata, as little-endian Float64 values.
const FAST_PHYSICS = "7e3bc1acb9638a37f0339ddeda90af7f2ac094cc32b3631f95f375916dfd26fd"
const DRIVER_FIELDS = split(
    "amplitude bath_proton_mass_ratio cutoff emax_kev emin_kev fall length_m mirror_ratio nu_s_inv number_flux_index omega_pe_s_inv rise v0_m_s",
)
# These two independently checked cutoffs predate run-bound preparation receipts.
# No v1 branch is accepted. New preparations use the v2 parent chain instead.
const HISTORICAL = Dict(
    744 => (
        cutoff = "1ff37314b4c5357773f9b64b50e94a4cc12e7ccd505e175a5c4e344c21769f0b",
        run = "858866ad8401b66b446b2495f95e14fdb92255dd6d2e792e23797e2243a1ef73",
        complete = "7d694c1f599aa3c7914ca95afb1990624a7615e6205928eb9303b4cc547ae15a",
    ),
    746 => (
        cutoff = "210cb99ae64d18389f388a08d04494c3a3bdeebae955171aa8f49a600e1e52aa",
        run = "bd0a3395bbbcf8e7d9eef55da7e8e8f1b1b6167791f3c3bfb70da716ea23973e",
        complete = "4757618aacf330921f73b149e39a98a5b756708eae9e9970a03a2bd39cb0344a",
    ),
)
const CUTOFF_KEY = "tau_0160.000000"
fresh_hist(t) = @sprintf("tau_%011.6f.toml", t)
fresh_times(mode) =
    mode == "initial" ? (first(OBS_TIMES),) :
    mode == "observed" ? OBS_TIMES : error("expected initial or observed")
digest(bytes) = bytes2hex(sha256(bytes))

function read_record(dir, key, hashes; expected = nothing)
    path = joinpath(dir, key)
    isfile(path) && !islink(path) || error("regular input file required: $path")
    bytes = read(path)
    sha = digest(bytes)
    isnothing(expected) || sha == expected || error("SHA-256 mismatch: $path")
    hashes[key] = sha
    return TOML.parse(String(bytes))
end

function closed_directory(dir, allowed)
    isdir(dir) && !islink(dir) || error("regular input directory required: $dir")
    found = Set(readdir(dir))
    found == Set(allowed) || error(
        "$dir: expected only $(join(sort(collect(allowed)), ", ")); found $(join(sort(collect(found)), ", "))",
    )
end

function check_history(run, done, seed)
    run["schema"] == "tps_prepare_run_v1" &&
        run["mode"] == "history" &&
        run["seed"] == seed &&
        run["nref"] == 200_000 &&
        run["dt_max"] == 0.0025 &&
        run["start"] == 160 &&
        done["end"] == 160.4 &&
        done["steps"] == 161 &&
        !haskey(done, "reset_sha256") ||
        error("expected complete nominal retained history for seed $seed")
    run["backend"] == "native Julia particles and spherical heat kernel" &&
        run["heat_grid_ns_nq_ntheta"] == [384, 2049, 2049] &&
        run["mass"] == 1836.15267 &&
        run["escape"] == 150 &&
        run["theta_i"] == 0.5 &&
        run["bath"] === true &&
        run["npz_sha256"] == FAST_NPZ &&
        run["json_sha256"] == FAST_JSON ||
        error("seed $seed: wrong preparation physics or fast driver")
    phys = run["physical"]
    Set(keys(phys)) == Set(DRIVER_FIELDS) || error("unexpected physical metadata fields")
    bits = htol.(reinterpret(UInt64, Float64[phys[k] for k in DRIVER_FIELDS]))
    digest(reinterpret(UInt8, bits)) == FAST_PHYSICS ||
        error("physical constants do not match the nominal fast driver")
    cutoff = run["prepared_from"]["checkpoint_sha256"]
    occursin(r"^[0-9a-f]{64}$", cutoff) && done["checkpoint_sha256"][CUTOFF_KEY] == cutoff ||
        error("seed $seed: branch did not start from its declared cutoff")
end

function check_parent(dir, hashes, run, seed)
    from = run["prepared_from"]
    d = read_record(dir, "preparation/complete.toml", hashes)
    if d["schema"] == "tps_prepare_complete_v2"
        p = read_record(dir, "preparation/run.toml", hashes; expected = d["run_sha256"])
        from["origin"] == "bound_preparation_v2" &&
            d["checkpoint_sha256"][CUTOFF_KEY] == from["checkpoint_sha256"] ||
            error("seed $seed: different bound preparation cutoff")
    elseif d["schema"] == "tps_prepare_complete_v1" &&
           from["origin"] == "historical_v1_independently_pinned_checkpoint"
        haskey(HISTORICAL, seed) &&
            HISTORICAL[seed].cutoff == from["checkpoint_sha256"] &&
            HISTORICAL[seed].complete == hashes["preparation/complete.toml"] ||
            error("seed $seed: unknown historical preparation cutoff")
        p = read_record(dir, "preparation/run.toml", hashes; expected = HISTORICAL[seed].run)
    else
        error("seed $seed: unrecognized preparation provenance")
    end
    p["schema"] == "tps_prepare_run_v1" &&
        p["mode"] == "preparation" &&
        p["seed"] == seed &&
        p["start"] == 0 &&
        p["nref"] == run["nref"] &&
        p["dt_max"] == (seed == 747 ? 0.02 : 0.04) &&
        d["end"] == 160 &&
        p["physical"]["fall"] == (seed == 744 ? 0.3 : 0.15) ||
        error("seed $seed: wrong nominal preparation metadata")
    npz, json =
        seed == 744 ?
        (
            "9efc2320483879bc47483f281991b50fafef445ceefc72e7621cb4f7ae3b28fd",
            "7fd5fa12424a3f09c881583d8286aa9a74aeaba25d27e58d92bd743aca75541e",
        ) : (FAST_NPZ, FAST_JSON)
    p["npz_sha256"] == npz &&
        p["json_sha256"] == json &&
        all(
            p[k] == run[k] for
            k in ("mass", "bath", "theta_i", "escape", "heat_grid_ns_nq_ntheta", "rng", "backend")
        ) &&
        all(
            p["source_sha256"][k] == run["source_sha256"][k] for
            k in ("state.jl", "evolve.jl", "heat.jl")
        ) &&
        all(p["physical"][k] == run["physical"][k] for k in DRIVER_FIELDS if k != "fall") ||
        error("seed $seed: preparation and branch physics differ")
end

function bound_history(dir, seed)
    seed in PRIMARY_SEEDS || error("expected a manuscript forecast seed: $PRIMARY_SEEDS")
    hashes = Dict{String,String}()
    done = read_record(dir, "complete.toml", hashes)
    done["schema"] == "tps_prepare_complete_v2" ||
        error("run-bound v2 branch completion required: $dir")
    run = read_record(dir, "run.toml", hashes; expected = done["run_sha256"])
    check_history(run, done, seed)
    check_parent(dir, hashes, run, seed)
    return (; done, run, hashes)
end

function decode_fresh(dir, mode, seed)
    times = fresh_times(mode)
    closed_directory(dir, ("run.toml", "complete.toml", "preparation", "histograms"))
    closed_directory(joinpath(dir, "preparation"), ("run.toml", "complete.toml"))
    closed_directory(joinpath(dir, "histograms"), fresh_hist.(times))
    (; done, run, hashes) = bound_history(dir, seed)
    obs = Dict{String,Any}()
    for t in times
        k = fresh_hist(t)
        t in done["observation_times"] || error("seed $seed: missing observation time $t")
        h = read_record(dir, "histograms/" * k, hashes; expected = done["histogram_sha256"][k])
        h["schema"] == "tps_prepare_observer_v1" && h["t"] == t && h["nref"] == run["nref"] ||
            error("$k: expected native observer at τ=$t for seed $seed")
        row = Dict{String,Any}(a => h[a] for a in ("t", "ne", "ni", "nref", "beam_current"))
        for sp in ("e", "i")
            species = h[sp]
            cv = species["covariance"]
            length(cv) == 3 &&
                all(r -> length(r) == 3 && all(isfinite, r), cv) &&
                cv[3][3] == species["variance"] &&
                species["mean3"][3] == species["mean"] ||
                error("$k: inconsistent $sp parallel moments")
            for a in ("counts", "edges")
                row[sp*"_"*a] = species[a]
            end
            row["N"*sp] = species["count"]
            row[sp*"_parallel_mean"] = species["mean"]
            row[sp*"_parallel_variance"] = species["variance"]
        end
        abs(h["ni"] * h["i"]["mean"] - h["ne"] * h["e"]["mean"] - h["beam_current"]) < 1e-11 ||
            error("$k: inconsistent measured current")
        row["e_cov"] = h["e"]["covariance"]
        obs["s$(seed)_tau_$t"] = row
    end
    return Dict("driver" => run["physical"], "observations" => obs, "input_sha256" => hashes)
end
