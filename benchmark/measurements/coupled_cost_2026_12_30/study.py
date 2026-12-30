"""Serial whole-operation cost at a common Case 50 endpoint error screen."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
PROFILES = (
    "plane_cic", "icn_plane_cic", "plane_tsc", "icn_plane_tsc",
    "plane_pcs", "icn_plane_pcs", "line_ngp", "event_line_ngp",
)
ARCHIVE = Path("benchmark/measurements/coupled_2026_12_27/sweeps.tsv")
INPUT_HASH = "aca66017a172b22b22aa9a71d2f0f206fdc73a158019d53e9418ebb1b4343514"
TARGET = 1e-2  # Study screen only. Leave every Case 50 decision unchanged.
COARSE = 1/16
OBS = ("seconds", "bytes", "gc_seconds", "compile_seconds")

def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()

def tsv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))

def write_tsv(path, records):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, records[0].keys(), delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(records)

def order(rows):
    xy = [(math.log2(step), math.log2(error)) for step,error in rows]
    center = statistics.fmean(x for x,y in xy)
    return sum((x-center)*y for x,y in xy)/sum((x-center)**2 for x,y in xy)

def profiles(repo):
    assert digest(repo/ARCHIVE) == INPUT_HASH, "archived inputs changed"
    raw = tsv(repo/ARCHIVE)
    assert len(raw) == 160
    baseline = []
    for p in PROFILES:
        by_size = {}
        for varied, q in (("step", 2), ("tolerance", 1)):
            rows = sorted(((float(r["value"]),float(r["error"])) for r in raw
                           if r["varied"] == varied and r["case"] == p), reverse=True)
            grid = (4,5,6,7,8) if varied=="step" else (6,8,10,12,14)
            assert [x for x,y in rows] == [2**(-e) for e in grid]
            exponent = order(rows)
            by_size[varied] = (rows,exponent,abs(exponent-q)<=0.25)
        step, tol = by_size["step"], by_size["tolerance"]
        h,error = next(row for row in step[0] if row[1]<=TARGET)
        baseline.append(dict(profile=p,step_order=step[1],step_pass=step[2],
                            tolerance_order=tol[1],tolerance_pass=tol[2],
                            original_coarse_error=step[0][0][1],matched_h=h,
                            archived_matched_error=error))
    assert [x["profile"] for x in baseline if not x["step_pass"]] == list(PROFILES[::2])
    assert all(row["tolerance_pass"] for row in baseline)
    return baseline

def summary(folder, warm, profile):
    # Build totals from the operations within each sample before computing
    # medians. The independent reference, audits of fixture bytes, and GC
    # forced between trials are excluded. See process logs for complete runs.
    summaries = []
    for stage in ("writer", "reader"):
        rows = tsv(folder/(stage+".tsv"))
        required = ["build_init","advance","diagnostics",
                    "continuity" if profile.endswith("ngp") else "effectivity",
                    "save_raw","save_archive","advance_next","record_next"] if stage=="writer" else [
                        f"{op}_{kind}" for op in ("build","load","advance") for kind in ("raw","archive")]
        wanted = [(int(r["sample"]),r["operation"]) for r in rows if int(r["sample"])>=0]
        assert sorted(wanted)==sorted((n,op) for n in range(warm+1) for op in required)
        for op in required+["total"]:
            samples = []
            for n in range(1,warm+1):
                selected = [r for r in rows if int(r["sample"])==n and
                            (op=="total" or op==r["operation"])]
                samples.append({k:sum(float(r[k]) for r in selected) for k in OBS})
            result = {"worker":stage, "operation":op, "warm_samples":warm}
            for metric in OBS:
                data = [s[metric] for s in samples]
                assert all(math.isfinite(x) and x>=0 for x in data)
                result["median_"+metric] = statistics.median(data)
            result["min_seconds"] = min(s["seconds"] for s in samples)
            result["max_seconds"] = max(s["seconds"] for s in samples)
            result["observed_worker_peak_bytes"] = max(int(r["process_peak_bytes"])
                                                      for r in rows if int(r["sample"])>=0)
            summaries.append(result)
    write_tsv(folder/"summary.tsv",summaries)

def run(args):
    repo, source, project, out = (p.resolve() for p in
        (args.repo,args.source or args.repo,args.project or args.source or args.repo,args.out))
    if out.exists() and any(out.iterdir()):
        raise ValueError("choose a new output directory")
    out.mkdir(exist_ok=True,parents=True)
    plan = profiles(repo)
    write_tsv(out/"frozen.tsv",plan)
    refs = [repo/ARCHIVE,repo/"validation/50_coupled_error_control/run.jl",
            repo/"validation/50_coupled_error_control/reference.jl",repo/"validation/common.jl",
            repo/"validation/mode_history.jl",source/"Project.toml",HERE/"operation.jl",
            Path(__file__).resolve()]
    refs += sorted((source/"src").rglob("*.jl"))
    refs += [p for p in [project/"Project.toml",project/"Manifest.toml"] if p.is_file()]
    assert (source/"src/HybridPlasmaPIC.jl").is_file()
    manifest = dict(platform=platform.platform(),python=sys.version,processor=platform.processor(),
                    project=str(project),source=str(source),target=TARGET,
                    initial_hashes={str(p):digest(p) for p in refs},args=sys.argv)
    (out/"inputs.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    if args.plan_only:
        print("Validated the historical eight-profile design. No simulations were run.")
        return 0
    if not (project/"Project.toml").is_file():
        raise ValueError("a resolved Julia project is required")
    results = []
    for profile in args.profiles:
        row = next(x for x in plan if x["profile"]==profile)
        h = row["matched_h"] if args.design=="matched" else COARSE
        folder = out/profile
        folder.mkdir()
        record = dict(profile=profile,h_max=h,error_target=TARGET,
                      endpoint_error="",reference_change="",within_target="",
                      writer_wall_seconds="",reader_wall_seconds="",status="incomplete")
        for worker in ("writer","reader"):
            command=[args.julia, "--startup-file=no","--threads=1,0","-O1",
                     "--check-bounds=yes","--heap-size-hint=1G",f"--project={project}",
                     str(HERE/"operation.jl"), str(repo), str(source), str(folder),
                     worker, profile, str(h), str(args.warm)]
            started=time.perf_counter()
            print(worker, profile, "h_max",h,flush=True)
            with (folder/(worker+".log")).open("w",encoding="utf-8") as log:
                print(json.dumps(command),file=log,flush=True)
                rc = subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,cwd=folder,
                       env={**os.environ,"OPENBLAS_NUM_THREADS":"1",
                            "JULIA_PKG_OFFLINE":"true","JULIA_NUM_THREADS":"1,0"}).returncode
            record[worker+"_wall_seconds"]=time.perf_counter()-started
            if rc:
                record["status"]=f"{worker} exited {rc}"
                break
        else:
            summary(folder,args.warm,profile)
            [reference]=tsv(folder/"reference.tsv")
            err=float(reference["endpoint_error"])
            record.update(reference)
            record["within_target"]=err<=TARGET
            record["status"]="passed" if err<=TARGET or args.design=="coarse" else "missed target"
        results.append(record)
        write_tsv(out/"decisions.tsv",results)
    assert manifest["initial_hashes"] == {str(p):digest(p) for p in refs}, "inputs changed"
    return int(any(r["status"]!="passed" for r in results))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo",type=Path,default=Path.cwd(),help="repository with Case 50 and archived sweeps")
    parser.add_argument("--source",type=Path,help="solver source tree, defaults to --repo")
    parser.add_argument("--project",type=Path,help="resolved environment directory, defaults to --source")
    parser.add_argument("--out",type=Path,required=True,help="new results directory")
    parser.add_argument("--julia",default="julia")
    parser.add_argument("--profiles",nargs="+",choices=PROFILES,default=PROFILES)
    parser.add_argument("--warm",type=int,default=3,help="measured samples after one unmeasured warmup")
    parser.add_argument("--design",choices=["coarse","matched"],default="matched")
    parser.add_argument("--plan-only",action="store_true")
    args=parser.parse_args()
    if args.warm<1 or len(set(args.profiles))!=len(args.profiles):
        parser.error("select distinct profiles and at least one warm sample")
    if not __debug__: parser.error("run Python with assertions enabled")
    raise SystemExit(run(args))
