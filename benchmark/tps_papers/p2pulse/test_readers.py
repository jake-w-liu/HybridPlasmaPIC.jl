"""Small producer-shaped histories and profiles: no paper arrays or solver required."""
import hashlib
from pathlib import Path
import tempfile
import unittest
import numpy as np
from check_band import read_run
from check_dmd import profile_overlap


class PulseReader(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory(); self.addCleanup(t.cleanup); self.dir=Path(t.name)
        self.raw=self.dir/'fields.c128'; self.a=np.zeros((3,6,2,1),'<c16'); self.a[0,5]=1.
        self.a.tofile(self.raw); self.digest=hashlib.sha256(self.raw.read_bytes()).hexdigest()
        shared='grid="unit"\nenergetic=true\ndt=0.5\nky=0.35\nn=2\ntmax=2.0\n'
        self.run=shared+f'complete=true\nmaxwell_degree=0\ncount=3\nsnapshot_dt=1.0\nfield_sha256="{self.digest}"\n'
        self.ext=shared+f'd=1\nsnapshot_sha256="{self.digest}"\n'
        (self.dir/'band.csv').write_text('parity,center\n')

    def load(self,run=None,ext=None):
        (self.dir/'run.toml').write_text(self.run if run is None else run)
        (self.dir/'extraction.toml').write_text(self.ext if ext is None else ext)
        return read_run(self.dir,self.dir)

    def test_complete_grid_and_extraction(self):
        np.testing.assert_array_equal(self.load()[1],self.a)
        for wrong in ('2.25','3','nan'):
            with self.assertRaisesRegex(ValueError,'time grid'):
                self.load(self.run.replace('tmax=2.0','tmax='+wrong))
        with self.assertRaisesRegex(ValueError,'incorrect extraction'):
            self.load(ext=self.ext.replace('ky=0.35','ky=0.4'))
        self.a[2,1,1,0]=np.nan; self.a.tofile(self.raw)
        h=hashlib.sha256(self.raw.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError,'nonfinite field'):
            self.load(self.run.replace(self.digest,h),self.ext.replace(self.digest,h))

    def test_every_profile_finite_and_exhausted(self):
        path=self.dir/'profile'; x=np.array([1+2j,-0.3j],dtype='<c16'); (1j*x).tofile(path)
        self.assertAlmostEqual(profile_overlap(path,x),1.)
        with path.open('ab') as f: f.write(b'?')
        with self.assertRaisesRegex(ValueError,'byte count'): profile_overlap(path,x)
        for bad in (x*np.nan,0*x):
            bad.tofile(path)
            with self.assertRaisesRegex(ValueError,'nonfinite or zero'): profile_overlap(path,x)


if __name__=='__main__': unittest.main()
