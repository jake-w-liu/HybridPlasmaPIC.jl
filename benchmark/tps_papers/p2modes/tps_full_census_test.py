"""Analytic, adversarial and interrupted-inventory tests; no plasma arrays required."""
from pathlib import Path
from hashlib import sha256
from tempfile import TemporaryDirectory
import cmath
import math
import shutil
import sys
import unittest
import numpy as np
from census_replay import replay
from verify_full_census import cross_samples, publish_new


MODELS=('em','es','mirror','delayed'); SECS=('boundary','-1','1')
CENTERS=[.043+.872j,.056+.945j,.050+.992j]
COUNTS={'em':(2,1),'es':(2,2),'mirror':(1,1),'delayed':(3,2)}


def loop(j):
    corners=[.024+.8j,.075+.8j,.075+1.05j,.024+1.05j]
    return [a+(b-a)*(k/n) for a,b,n in zip(corners,corners[1:]+corners[:1],[v*2**j for v in (6,24,6,24)]) for k in range(n)]


def value(z,m,s):
    d=(z-1.3j)*cmath.exp((1+4j)*z)
    if s!='boundary':
        for pole in CENTERS[:COUNTS[m][0 if s=='-1' else 1]]: d*=z-pole
    return cmath.phase(d), 950+math.log(abs(d))  # non-windable log magnitude, exp(logabs) would overflow


def receipt(n, maximum, counts, passed):
    return f'samples={n}\ncomplete={str(passed).lower()}\nmaximum_phase_increment={maximum!r}\n[integers]\n'+''.join(
        f'"{m}:{s}"={counts[m,s]}\n' for m in MODELS for s in SECS)


def fixture(folder):
    written={}; ledger=[]
    for j in range(3):
        nodes=loop(j)
        for z in nodes:
            if z in written: continue
            text=f'lambda=[{z.real!r},{z.imag!r}]\n'
            for m in MODELS:
                for s in SECS:
                    p,x=value(z,m,s); text+=f'[determinants.{m}."{s}"]\nphase={p!r}\nlogabs={x!r}\n'
                    if s!='boundary':text+='action_error=5e-15\nparity_leak=8e-14\n'
            i=len(written)+1; data=text.encode(); written[z]=i; (folder/f'node_{i}.toml').write_bytes(data)
            ledger.append(f'{i}\t{sha256(data).hexdigest()}\n')
        counts={}; maximum=0.
        for m in MODELS:
            for s in SECS:
                unit=np.exp(1j*np.array([value(z,m,s)[0] for z in nodes])); arcs=np.angle(np.roll(unit,-1)/unit)
                counts[m,s]=int(np.rint(np.sum(arcs)/(2*np.pi))); maximum=max(maximum,float(np.max(abs(arcs))))
        text=receipt(len(nodes),maximum,counts,j==2); (folder/f'level_{j}.toml').write_text(text)
    (folder/'complete.toml').write_text(text); (folder/'node-sha256.tsv').write_text(''.join(ledger))


class TestFullCensus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base_tmp=TemporaryDirectory(); cls.base=Path(cls.base_tmp.name); fixture(cls.base)

    @classmethod
    def tearDownClass(cls): cls.base_tmp.cleanup()

    def setUp(self):
        self.t=TemporaryDirectory(); self.addCleanup(self.t.cleanup); self.dir=Path(self.t.name)/'census'
        shutil.copytree(self.base,self.dir)

    def rejects(self,reason):
        with self.assertRaisesRegex(ValueError,reason):replay(self.dir)

    def rehash(self,i):
        proof=self.dir/'node-sha256.tsv'; d=proof.read_text().splitlines(); data=(self.dir/f'node_{i}.toml').read_bytes()
        d[i-1]=f'{i}\t{sha256(data).hexdigest()}'; proof.write_text('\n'.join(d)+'\n')

    def test_analytic(self):
        pts,r=replay(self.dir); self.assertEqual(len(pts),240)
        q=r['rounds'][-1]['columns']
        for m in MODELS:
            self.assertEqual(q[m+':boundary']['integer'],0)
            for idx,s in enumerate(('-1','1')):self.assertEqual(q[m+':'+s]['integer'],COUNTS[m][idx])
        self.assertEqual(q['mirror/em:-1']['integer'],-1);self.assertEqual(q['delayed/em:-1']['integer'],1)
        self.assertEqual(q['delayed/em:1']['integer'],1)
        self.assertLess(q['delayed/em:-1']['max_arc_rad'],math.pi/3)
        # Corrupted shared physical value must fail even if all hash witnesses and counts match.
        tables={'em':{pts[0].xy:{'em:-1':(pts[0].values['em:-1'][0],998.)}}}
        with self.assertRaisesRegex(ValueError,'shared physical'):cross_samples(pts,tables,False)

    def test_interrupted_and_forged_marker(self):
        marker=self.dir/'complete.toml'; forged=marker.read_bytes(); marker.unlink()
        (self.dir/'level_2.toml').unlink(); proof=self.dir/'node-sha256.tsv'
        for i in range(125,241):(self.dir/f'node_{i}.toml').unlink()
        proof.write_text('\n'.join(proof.read_text().splitlines()[:124])+'\n')
        self.rejects('absent'); pts,r=replay(self.dir,prefix=True)
        self.assertEqual(len(pts),124); self.assertFalse(any(v['producer_gate'] for v in r['rounds']))
        marker.write_bytes(forged); self.rejects('no independently accepted complete grid')

    def test_missing_and_aliased(self):
        f=self.dir/'node_100.toml'; f.rename(self.dir/'node_0100.toml'); self.rejects('noncanonical')
        (self.dir/'node_0100.toml').unlink(); self.rejects('missing, duplicate or extra')

    def test_swapped_and_duplicate_coordinates_even_if_rehashed(self):
        a=self.dir/'node_7.toml'; b=self.dir/'node_8.toml'; aa,bb=a.read_bytes(),b.read_bytes()
        a.write_bytes(bb); b.write_bytes(aa); self.rehash(7); self.rehash(8); self.rejects('association')
        b.write_bytes(bb); self.rehash(8); self.rejects('association')

    def test_byte_witness_and_nonfinite(self):
        p=self.dir/'node_239.toml'; original=p.read_text()
        # Finite change at a non-reference node need not change *any* winding.
        raw=original.replace('logabs=', 'logabs=1',1); p.write_text(raw); self.rejects('digest mismatch')
        altered=original.replace('parity_leak=8e-14','parity_leak=nan',1);p.write_text(altered);self.rehash(239)
        self.rejects('not a finite real')
        p.write_text(original.replace('action_error=5e-15','action_error=2e-4',1));self.rehash(239);self.rejects('action/parity')
        p.write_text(original.replace('logabs=','garbage=',1));self.rehash(239);self.rejects('wrong or missing columns')

    def test_forged_level_and_endpoint(self):
        p=self.dir/'level_1.toml'; p.write_text(p.read_text().replace('complete=false','complete=true'))
        self.rejects('forged completion'); shutil.copy(self.base/p.name,p)
        p=self.dir/'complete.toml';p.write_text(p.read_text().replace('"em:-1"=2','"em:-1"=1'));self.rejects('incorrect native integers')
        p.write_text('complete=true\n');self.rejects('missing columns')

    def test_no_witness_no_certificate(self):
        (self.dir/'node-sha256.tsv').unlink();self.rejects('contemporaneous byte witness')

    def test_atomic_no_overwrite(self):
        out=Path(self.t.name)/'cert.json'; publish_new(out,b'old\n')
        with self.assertRaises(FileExistsError):publish_new(out,b'new\n')
        self.assertEqual(out.read_bytes(),b'old\n')


if __name__=='__main__': unittest.main(verbosity=2)
