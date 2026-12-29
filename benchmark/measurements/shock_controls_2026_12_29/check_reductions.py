# Manifest checks and inexpensive independent tests of retained rows.
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]).resolve()

def check(script, filename):
    result = subprocess.run(
        [sys.executable, '-B', str(HERE / script), str(filename), str(ROOT)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False,
    )
    return result.returncode

def modify(lines, key, value, row=1):
    fields = lines[0].split('\t')
    slot = fields.index(key)
    parts = lines[row].split('\t')
    parts[slot] = value
    updated = list(lines)
    updated[row] = '\t'.join(parts)
    return updated

class Controls(unittest.TestCase):
    def test_inlet(self):
        self.assertEqual(check('inlet_check.py', HERE/'inlet.tsv'), 0)
        lines = (HERE/'inlet.tsv').read_text(encoding='utf-8').splitlines()
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'inlet.tsv'
            for trial in (lines[:-1], modify(lines,'up','0'), modify(lines,'time','0.101'), modify(lines,'overshoot','1.25',20)):
                path.write_text('\n'.join(trial)+'\n',encoding='utf-8')
                self.assertNotEqual(check('inlet_check.py',path),0)

    def test_rates(self):
        self.assertEqual(check('rates_check.py', HERE/'rates.tsv'), 0)
        lines = (HERE/'rates.tsv').read_text(encoding='utf-8').splitlines()
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'rates.tsv'
            for trial in (lines[:-1], modify(lines,'eq7','0.00'), modify(lines,'up','0'), modify(lines,'potential','0.6',20)):
                path.write_text('\n'.join(trial)+'\n',encoding='utf-8')
                self.assertNotEqual(check('rates_check.py',path),0)

    def test_wall(self):
        self.assertEqual(check('wall_check.py', HERE/'wall'), 0)
        lines = (HERE/'wall_ledger.tsv').read_text(encoding='utf-8').splitlines()
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'wall_ledger.tsv'
            profile=Path(d)/'wall_profiles.tsv'
            profile.write_bytes((HERE/'wall_profiles.tsv').read_bytes())
            for trial in (lines[:-1], modify(lines,'wall_res','0.00'), modify(lines,'time','0'), modify(lines,'worst_energy','0.1')):
                path.write_text('\n'.join(trial)+'\n',encoding='utf-8')
                self.assertNotEqual(check('wall_check.py',Path(d)/'wall'),0)

if __name__=="__main__":
    unittest.main(argv=[sys.argv[0]])
