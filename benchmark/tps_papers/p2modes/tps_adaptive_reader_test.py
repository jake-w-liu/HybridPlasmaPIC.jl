"""Cross-language tests and destructive controls on TEMPORARY copies only.

python -B tps_adaptive_reader_test.py EXPERIMENT --uniform-source ORIGINAL
 [--analytic] [--archive PINNED_ARCHIVE]
"""
import argparse
import contextlib
import hashlib
import io
import math
from pathlib import Path
import shutil
import struct
import tempfile
import unittest
from adaptive_replay import ARC, ABS, BEND, COLUMNS, Point, Q, SECTORS, mesh, replay_adaptive, xy, wrap
from verify_adaptive_census import main as verify_cli


def rehash(root,t):
    lane=root/f'lane_{1+t%2}'; p=lane/'points-sha256.tsv'; h=hashlib.sha256((lane/f'p_{t}.bin').read_bytes()).hexdigest()
    p.write_text(''.join(f'{t}\t{h}\n' if line.startswith(f'{t}\t') else line for line in p.read_text().splitlines(keepends=True)))


class AdaptiveEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.points,cls.report=replay_adaptive(ARGS.experiment,ARGS.uniform_source)

    def setUp(self):
        d=tempfile.TemporaryDirectory();self.addCleanup(d.cleanup);self.tmp=Path(d.name);self.a=self.tmp/'experiment'
        shutil.copytree(ARGS.experiment,self.a);self.uniform=ARGS.uniform_source

    def refused(self,pattern):
        with self.assertRaisesRegex((ValueError,OSError),pattern): replay_adaptive(self.a,self.uniform)

    def test_nested_known_counts_and_no_dyadic_duplicates(self):
        rows=self.report['rounds']; self.assertEqual([r['samples'] for r in rows[:2]],[60,180]);self.assertEqual(rows[1]['measured_subdivided_edges'],60)
        self.assertEqual(sum(t%Q==0 for t in self.points),60)
        self.assertTrue(all(r['resolved'] and max(r['max_arc_rad'].values())<ARC and r['parent_column_hazards']==0 for r in rows[-2:]))
        self.assertEqual(rows[-1]['integer'],rows[-2]['integer']);self.assertEqual(len(rows[-1]['integer']),18)
        self.assertEqual(rows[-2]['next_policy'],'all-column-extrema-and-fixed-calibration')
        self.assertLess(self.report['maximum_action_error'],1e-9);self.assertLess(self.report['maximum_parity_leak'],1e-9)
        if ARGS.analytic:
            self.assertTrue(any(r['absolute_hidden_turns'] for r in rows));self.assertTrue(any(r['maximum_log_magnitude_bend']>=BEND for r in rows))
            n=rows[-1]['integer'];self.assertEqual([n[k] for k in ('em:-1','em:1','es:-1','es:1','mirror/em:-1','delayed/em:1')],[2,1,2,2,-1,1])
            self.assertNotEqual(rows[0]['integer'],n);self.assertGreater(rows[-1]['columns']['em:boundary']['minimum_log_magnitude'],950)

    def test_missing_active_endpoint(self):
        (self.a/'adaptive-endpoint.toml').unlink(); self.refused('no native endpoint')
        # The normal CLI must not read any archived count or publish a partial.
        dest=self.tmp/'not-a-certificate';msg=io.StringIO()
        with contextlib.redirect_stderr(msg):
            self.assertEqual(verify_cli([str(self.tmp/'nonexistent-archive'),str(self.a),'--uniform-source',str(self.uniform),'--output',str(dest)]),1)
        self.assertIn('no native endpoint',msg.getvalue()); self.assertFalse(dest.exists())

    def test_corrupt_finite_bytes(self):
        f=next((self.a/'lane_1').glob('p_*.bin'));b=bytearray(f.read_bytes()); struct.pack_into('<d',b,40,3.25); f.write_bytes(b)
        self.refused('SHA mismatch')

    def test_swapped_binary_even_if_rehashed(self):
        f,g=list((self.a/'lane_2').glob('p_*.bin'))[:2]; a,b=f.read_bytes(),g.read_bytes();f.write_bytes(b);g.write_bytes(a)
        for q in (f,g): rehash(self.a,int(q.stem[2:]))
        self.refused('misbound binary')

    def test_nonfinite_and_failed_action_even_if_rehashed(self):
        f=next((self.a/'lane_1').glob('p_*.bin')); b=f.read_bytes();t=int(f.stem[2:])
        for off,v,msg in ((40,math.nan,'finite'),(64,5e-8,'kinetic action'),(72,-1.,'parity audit')):
            with self.subTest(case=msg):
                a=bytearray(b);struct.pack_into('<d',a,off,v);f.write_bytes(a);rehash(self.a,t); self.refused(msg)
        f.write_bytes(b+b'x');rehash(self.a,t);self.refused('length')

    def test_skip_even_one_global_calibration_with_matching_lane_receipts(self):
        p=self.a/'plans/plan_0.txt';rows=p.read_bytes().splitlines(keepends=True);p.write_bytes(b''.join(rows[1:]))
        for lane in (1,2): (self.a/f'lane_{lane}/done_0.sha256').write_text(hashlib.sha256(p.read_bytes()).hexdigest()+'\n')
        self.refused('wrong selected edges')

    def test_reordered_or_duplicated_batch(self):
        p=self.a/'lane_2/points-sha256.tsv';lines=p.read_text().splitlines(keepends=True)
        p.write_text(''.join([lines[1],lines[0],*lines[2:]]));self.refused('out of order')
        p.write_text(''.join([*lines,lines[0]]));self.refused('duplicate')

    def test_forbidden_dyadic_extra_or_post_endpoint_coordinate(self):
        p=self.a/'lane_2/points-sha256.tsv';b=p.read_bytes();p.write_bytes(b+f'{Q}\t'.encode()+b'0'*64+b'\n');self.refused('dyadic')
        p.write_bytes(b);(self.a/'lane_2/p_9999999.bin').write_bytes(b'');self.refused('inventory')

    def test_forged_report_or_final_marker(self):
        r=self.a/'rounds/round_0.toml'; orig=r.read_text(); self.assertIn('complete = false',orig)
        r.write_text(orig.replace('complete = false','complete = true'));self.refused('incorrect adaptive summary')
        r.write_text(orig);shutil.copyfile(r,self.a/'adaptive-endpoint.toml');self.refused('incorrect adaptive')

    def test_one_resolved_mesh_is_not_an_endpoint(self):
        rows=self.report['rounds']; first=next(r for r in rows if r['resolved'])
        self.assertFalse(first['complete']); p=self.a/'rounds'/f"round_{first['round']}.toml"
        b=p.read_bytes().replace(b'complete = false',b'complete = true')
        p.write_bytes(b);(self.a/'adaptive-endpoint.toml').write_bytes(b)
        self.refused('incorrect adaptive summary')

    def test_external_model_directory_is_not_a_seal(self):
        src=self.a/'model-source'; external=self.tmp/'other-model'
        src.rename(external); src.symlink_to(external, target_is_directory=True)
        self.refused('model-source directory')

    def test_bad_source_parameters_and_real_base_manifest(self):
        f=self.a/'model-source/tps_trapped.jl'; b=f.read_bytes();f.write_bytes(b+b'\n');self.refused('physical implementation');f.write_bytes(b)
        # Replicate *only* the immutable base in scratch, not the live full directory.
        self.uniform=self.tmp/'other-producer';shutil.copytree(self.a/'base',self.uniform)
        p=self.uniform/'level_0.toml'; b=p.read_bytes();p.write_bytes(b+b'\n');self.refused('producer level manifest');p.write_bytes(b)
        p=self.uniform/'node_7.toml';p.write_bytes(p.read_bytes()+b'\n');self.refused('original physics bytes')

    def test_absolute_ratio_and_zero_net_cancellation_gates(self):
        # Each ABS arc < pi/3. A controlled/open arc is 1.4 rad, or all
        # arcs are < pi/3 but a zero-net excursion exceeds pi/3 total variation.
        def series(t,p,e,mag):
            v={k:(0.,0.) for k in COLUMNS}
            if t==Q//3:
                v['em:1']=(p,mag);v['mirror:1']=(e,0.)
                v['mirror/em:1']=(wrap(e-p),-mag);v['delayed/em:1']=(wrap(-p),-mag)
            return Point(xy(t),v,0.,0.)
        for p,e,mag,expected in ((.70,-.70,0.,'ratio'),(.66,0.,0.,'backtrack'),(0.,0.,2.,'logbend')):
            with self.subTest(case=expected):
                ts=range(0,60*Q,Q//3);pts={t:series(t,p,e,mag) for t in ts};r,c,plan,h=mesh(pts,list(range(0,60*Q,Q)))
                self.assertLess(max(c[k]['max_arc_rad'] for k in ABS),ARC);self.assertFalse(r['resolved']);self.assertTrue(plan)
                if expected=='ratio': self.assertGreater(c['mirror/em:1']['max_arc_rad'],ARC)
                elif expected=='backtrack': self.assertGreater(r['maximum_backtrack_rad'],ARC);self.assertEqual(r['absolute_hidden_turns'],0)
                else: self.assertGreater(r['maximum_log_magnitude_bend'],BEND)

    def test_analytic_endpoint_is_not_a_physical_release(self):
        if not (ARGS.analytic and ARGS.archive): self.skipTest('analytic fixture plus physical reference required')
        dest=self.tmp/'never-publish'; msg=io.StringIO()
        with contextlib.redirect_stderr(msg):
            self.assertEqual(verify_cli([str(ARGS.archive),str(self.a),'--uniform-source',str(self.uniform),'--output',str(dest)]),1)
        self.assertIn('shared physical logdet mismatch',msg.getvalue());self.assertFalse(dest.exists())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('experiment',type=Path);p.add_argument('--uniform-source',required=True,type=Path)
    p.add_argument('--analytic',action='store_true');p.add_argument('--archive',type=Path)
    ARGS=p.parse_args();unittest.main(argv=['tps_adaptive_reader_test.py'],verbosity=2)
