"""Independent projections from archived grids for comparison to study.py receipts."""
from fractions import Fraction as Q
from pathlib import Path
import csv, math, sys
from study import profiles, tsv, write_tsv, HERE

if not __debug__:
    raise RuntimeError("assertions are required")
repo=Path(sys.argv[1])
archive=repo/"benchmark/measurements/coupled_2026_12_27"
transfers=tsv(archive/"transfers.tsv")
flights=tsv(archive/"flights.tsv")
projections=[]
for profile in profiles(repo):
    name=profile["profile"]
    ngp=name.endswith("ngp")
    icn=name.startswith("icn")
    # Highest non-null wave number in each periodic direction.
    wave=2*math.pi*math.hypot(3,0 if ngp else 2/0.75)
    for archived in (r for r in transfers if r["name"]==name):
        h=float(archived["h"])
        grid=[r for r in flights if r["name"]==name and float(r["h"])==h]
        dt=[float(r["dt"]) for r in grid]
        J=sum(int(r["ngp_crossings"]) for r in grid)
        G=sum(int(r["ngp_crossings"])>0 for r in grid)
        A=len(grid)
        assert A==int(archived["accepted"]) and J==int(archived["ngp_crossings"])
        assert int(archived["retries"])==0 and min(dt)>0
        assert float(sum(map(Q,dt))-Q(1,2))==float(archived["clock_defect"])
        assert math.isclose(wave,float(archived["omega"]),rel_tol=1e-14)
        # Square the vacuum update matrix. The antisymmetric cross terms cancel.
        z=[wave*d for d in dt]
        loss=[q**4*(q*q-4)/16 if icn else q**4/4 for q in z]
        gain=math.exp(0.5*math.fsum(map(math.log1p,loss)))
        assert math.isclose(gain,float(archived["measured_gain"]),rel_tol=2e-12)
        norm=math.hypot(*(float(archived[k]) for k in ("x","v","E","B")))
        assert math.isclose(norm,float(archived["error"]),rel_tol=1e-13)
        # Each continuous call includes initial seed work, admission and
        # verification. Its two marker populations are due exactly once.
        # NGP seed work is outside cumulative counters. Every trial has
        # one incoming charge and four current visits per mobile marker.
        # A jump inventory costs another N visits plus two per crossing.
        N=16 if ngp else 32
        T,F,D=(A,2*A*N,(5*A+G)*N+2*J) if ngp else (2*A,N*(4*A+1),N*(18*A+4))
        projections.append(dict(profile=name,h_max=h,screened=h==profile["matched_h"],
            accepted=A,refused=0,jumps=J,trials=T,forces=F,deposits=D,
            vacuum_gain=gain,archived_endpoint_norm=norm))
assert len(projections)==40 and sum(r["screened"] for r in projections)==8
write_tsv(HERE/"projections.tsv",projections)
print("reconstructed vacuum amplification, endpoint norms and exact clocks",len(projections))
for r in projections:
    if r["screened"]:
        print(r["profile"],r["h_max"],r["accepted"],r["trials"],r["forces"],r["deposits"])
for root in sys.argv[2:]:
    for decision in tsv(Path(root)/"decisions.tsv"):
        name,h=decision["profile"],float(decision["h_max"])
        assert decision["status"]=="passed",decision
        [wanted]=[r for r in projections if r["profile"]==name and r["h_max"]==h]
        measured=tsv(Path(root)/name/"receipts.tsv")
        assert len(measured)>=2
        for row in measured:
            for k in ("accepted","refused","trials","forces","deposits"):
                assert int(row[k])==wanted[k],(name,k,int(row[k]),wanted[k])
            if name.endswith("ngp"):
                assert int(row["jumps_or_different_charges"])==wanted["jumps"]
        print("counter matches",name,len(measured))
