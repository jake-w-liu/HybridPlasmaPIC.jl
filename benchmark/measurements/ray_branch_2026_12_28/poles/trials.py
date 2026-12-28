from pathlib import Path
import sys
import statistics, re
root=Path(__file__).resolve().parent
stem = "rf86"
if __name__ == "__main__" and sys.argv[1:] == ["corrected"]:
    root = root / "corrected"
    stem = "rh135"
for r in "ei":
    for prefix in ("a","b"):
        stats=[]
        for j in (1,2,3):
            log=root/f"{stem}{r}{prefix}{j}.txt"
            content=log.read_text(encoding="utf-8")
            assert "exit = 0" in content
            ctrls=re.findall(r'trial = (\d+), name = :control, time = ([\d.e+\-]+), bytes = (\d+), gctime = ([\d.e+\-]+)',content)
            assert [int(row[0]) for row in ctrls] == [4,8,4]
            time=[float(row[1]) for row in ctrls]
            bt=[int(row[2]) for row in ctrls]
            blocks=content.split("Timed blocks\n")[1]
            times=[float(x) for x in re.findall(r', time = ([\d.e+\-]+), bytes',blocks)]
            bytes=[int(x) for x in re.findall(r', bytes = (\d+), gctime',blocks)]
            gc=[float(x) for x in re.findall(r', gctime = ([\d.e+\-]+), peak_bytes',blocks)]
            sizes=re.findall(r'steps = (\d+), raw_bytes = (\d+), archive_bytes = (\d+)',blocks)
            assert [int(row[0]) for row in sizes]==[32,64,96,128]
            assert len(times)==len(bytes)==len(gc)==25
            stats.append((sum(times),sum(bytes),sum(gc),time[2]/time[0],time[1]/time[0],bt[1]/bt[0],int(sizes[-1][1])/int(sizes[0][1]),bytes[19]/bytes[1]))
        if stats:
            print(r,prefix,len(stats),"writers")
            for k,col in zip(("total_s","total_B","total_GC_s","4/4_t","8/4_t","8/4_B","raw_last/first","last/first_advance_B"),zip(*stats)):
                print(k, "median",round(statistics.median(col),5),"min",round(min(col),5),"max",round(max(col),5))
