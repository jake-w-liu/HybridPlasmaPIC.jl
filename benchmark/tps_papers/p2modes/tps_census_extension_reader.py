"""Cross-language negative tests against the *actual Julia-produced* analytic fixture."""
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
import shutil
import sys
from census_replay import replay
from census_extension_replay import replay_extension


def refusal(call, message):
    try: call()
    except ValueError as err:
        if message not in str(err): raise
        print('refused:',err)
    else: raise AssertionError('accepted corrupted contour: '+message)


def test(root):
    refusal(lambda:replay(root/'uniform'),'unresolved or changing native ratio')
    pts,r=replay_extension(root/'extension'); s=r['rounds'][-1]['columns']
    if not (len(pts)>240 and r['rounds'][-1]['producer_gate'] and
            [s[k]['integer'] for k in ('mirror/em:-1','delayed/em:-1','delayed/em:1')]==[-1,1,1]):
        raise AssertionError('lost independently verified analytic counts')
    print(f"checked {r['uniform_nodes']} original + {r['extra_nodes']} distinct new native coordinates, {len(r['rounds'])} rounds")
    with TemporaryDirectory() as t:
        p=Path(t)/'mutated'; shutil.copytree(root/'extension',p); check=lambda:replay_extension(p)
        f=p/'extra_1.toml'; g=p/'extra_2.toml'; original=f.read_bytes(); f.write_bytes(g.read_bytes())
        refusal(check,'byte witness'); proof=p/'extra-sha256.tsv'; before=proof.read_bytes(); lines=before.decode().splitlines()
        lines[0]='1\t'+sha256(f.read_bytes()).hexdigest(); proof.write_text('\n'.join(lines)+'\n')
        refusal(check,'association'); f.write_bytes(original); proof.write_bytes(before)
        g.unlink();refusal(check,'missing, duplicate or excessive');shutil.copy(root/'extension'/g.name,g)
        marker=p/'complete.toml'; marker.write_bytes((p/'round_0.toml').read_bytes());refusal(check,'forged or inconsistent')
        shutil.copy(root/'extension'/marker.name,marker); (p/'uniform'/'node_1.toml').write_bytes(b'bad')
        refusal(check,'digest mismatch')


if __name__=='__main__': test(Path(sys.argv[1]))
