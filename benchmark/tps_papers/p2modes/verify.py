"""Post-solve comparison only. No generation or Newton routine imports this file."""
from pathlib import Path
import argparse
import io
import json
import tomllib
import numpy as np
from live_blocks import checked, manifest

OPEN = {
    ('coarse', -1, 'em'): 'coupled/dilute8p6_corr010_q320_B150_em',
    ('coarse', 1, 'em'): 'physics/dilute8p6_a010_competitor_plus0871',
    ('fine', -1, 'em'): 'stationary/DILUTE8P6_REFINED_N32P7',
    ('fine', 1, 'em'): 'stationary/DILUTE8P6_A010_EM_PLUS_FINE_N32P7',
    ('coarse', -1, 'es'): 'coupled/dilute8p6_corr010_q320_B150_es',
    ('coarse', 1, 'es'): 'physics/dilute8p6_a010_es_plus0871',
    ('fine', -1, 'es'): 'coupled/dilute8p6_A010_ES_MINUS_N32P7',
    ('fine', 1, 'es'): 'physics/DILUTE8P6_A010_ES_PLUS_FINE_N32P7',
}


def vector(path, size):
    with path.open('rb') as f:
        shape = tuple(map(int, f.readline().split()))
        if shape != (size, 1):
            raise ValueError(f'{path.name}: expected {(size, 1)}, got {shape}')
        a = np.frombuffer(f.read(), '<c16')
    if len(a) != size or not np.isfinite(a).all():
        raise ValueError('missing/nonfinite/oversized data: ' + str(path))
    return a


def gate(value, maximum, name):
    if not np.isfinite(value) or not 0 <= value <= maximum:
        raise ValueError(f'{name}: {value} outside [0, {maximum}]')
    return float(value)


def particle_weights():
    # Independent half-normal quadrature: QR of weighted Chebyshev functions,
    # not the geometry generator's tridiagonal Stieltjes recurrence. Eigenvalues
    # of multiplication by velocity give the 12 positive half-range nodes.
    x,w = np.polynomial.legendre.leggauss(128)
    y = 8*(1+x)
    q,_ = np.linalg.qr(np.sqrt(8*w*np.exp(-y*y/2))[:,None]*
                       np.polynomial.chebyshev.chebvander((y-3.5)/4,11))
    velocities = np.linalg.eigvalsh(q.T@(y[:,None]*q))/52
    if not np.all(velocities>0):
        raise ValueError('invalid half-range velocities')
    return np.repeat(velocities,6)/(4*52**2)


def checkpoint(grid, parity, kind, network):
    if network == 'open':
        return OPEN[grid, parity, kind]
    if (kind,grid,parity,network) == ('em','fine',-1,'positive'):
        return 'exterior/DILUTE8P6_A010_MINUS_FINE_COMMON_X_Rp030'
    if kind != 'em' or network not in ('mirror', 'delayed'):
        raise ValueError('incompatible control')
    if (grid, parity, network) == ('coarse', -1, 'mirror'):
        return 'exterior/DILUTE8P6_CORR010_Q320_B150_EM_X_MIRROR_m90'
    branch = 'PLUS' if parity == 1 else 'MINUS'
    refine = '_FINE' if grid == 'fine' else ''
    tag = '0000' if network == 'mirror' else '1780'
    return f'exterior/DILUTE8P6_A010_{branch}{refine}_COMMON_X_T{tag}'


def check_mode(root, catalog, folder, grid, parity, kind, network):
    folder = folder / network
    md = tomllib.loads((folder / 'mode.toml').read_text())
    z = complex(*md['lambda'])
    es = kind == 'es'
    if (md['grid'], md['parity'], md['electrostatic'], md['r_X'], md['tau_X']) != (
            grid, parity, es, {'open':0.,'positive':.3,'mirror':-.9,'delayed':-.9}[network],
            1.78 if network == 'delayed' else 0):
        raise ValueError('wrong experimental cell')
    n, degree = (24, 5) if grid == 'coarse' else (32, 7)
    m = n*(degree+1)
    nf = 2 if es else 4
    sizes = dict(current=3*m, field=5*m, incoming=144, outgoing=144, residual=3*m,
                 physical_current=3*m, left_face=nf, right_face=nf, trapped_ambient=3*m,
                 trapped_energetic=3*m, passing=3*m, cold=3*m)
    arr = {name: vector(folder / (name + '.bin'), size) for name, size in sizes.items()}
    gate(abs(np.linalg.norm(arr['current'])-1), 2e-12, 'unit gauge')
    measured = gate(np.linalg.norm(arr['residual']), 2e-8, 'full residual array')
    gate(abs(md['full_action_residual']-measured), 1e-13, 'reported residual vs array')
    gate(md['parity_leakage'], 1e-9, 'parity leakage')
    gate(md['elimination_residual'], 1e-9, 'boundary elimination')
    label = 'dense' if 'dense_residual' in md else 'all_population'
    gate(md[label+'_residual'], 2e-8, 'independent action')
    gate(md[label+'_action_difference'], 2e-9, 'independent action difference')
    # Check actual component data, not simply the summary's certification flags.
    components = ['trapped_ambient', 'trapped_energetic', 'passing', 'cold']
    gate(np.linalg.norm(sum(arr[k] for k in components)-arr['physical_current']), 1e-12, 'population sum')
    for k, label in zip(components, ['ambient_trapped', 'energetic_trapped', 'passing', 'cold']):
        w = np.vdot(arr['field'][:3*m], arr[k]).real/2
        gate(abs(md['work'][label]-w), 1e-12, label+' power')
    # Same auxiliary material used in both EM and ES: independent current check.
    ss, dd = .002*z/(z*z+1.5**2), .002*1.5/(z*z+1.5**2)
    sigma = np.array([[.002/z,0,0],[0,ss,-dd],[0,dd,ss]])
    physical = arr['current'] + (sigma @ arr['field'][:3*m].reshape(3,m)).ravel()
    gate(np.linalg.norm(physical-arr['physical_current']-arr['residual']), 1e-12, 'reconstructed closure')
    # Signed reflected DG coefficients and incident/emitted velocity channels.
    # Spatial inversion changes polar Ex/Jx and axial By/Bz with opposite sign.
    phase=(-1.)**np.arange(degree+1)
    symmetry={}
    for label in ['current','field','physical_current',*components]:
        signs=np.array([-1,1,1,-1,-1] if label=='field' else [-1,1,1])
        a=arr[label].reshape(len(signs),n,degree+1)
        symmetry[label]=gate(np.linalg.norm(a-parity*signs[:,None,None]*phase*a[:,::-1,:])/
                             np.linalg.norm(a),2e-8, 'modal parity '+label)
    for label in ['incoming','outgoing']:
        x=arr[label].reshape(2,12,6)
        symmetry[label]=gate(np.linalg.norm(x[0]-parity*x[1,::-1])/np.linalg.norm(x),2e-8,'trace parity '+label)
    if not es:
        if len(md['faces'])!=2:
            raise ValueError('missing direct face budget')
        wp = particle_weights()
        for side,(face,s,budget) in enumerate(zip(('left_face','right_face'),(-1,1),md['faces'])):
            ey, ez, by, bz = arr[face]
            flux = s*(ey*bz.conj() - ez*by.conj()).real/2
            gate(abs(flux-budget['source_photon']), 1e-13, 'electromagnetic outflow')
            wo, wi = (wp[::-1],wp) if side==0 else (wp,wp[::-1])
            part = wo@abs(arr['outgoing'].reshape(2,72)[side])**2 - wi@abs(arr['incoming'].reshape(2,72)[side])**2
            gate(abs(part-budget['source_particle']),3e-15,'direct half-range particle outflow')
            # The added optical network is identity on each particle port.
            gate(abs(part-budget['medium_particle']),3e-15,'transparent kinetic ports')
            balance = flux + part - budget['medium_particle'] - budget['medium_photon']
            gate(abs(balance-2*z.real*budget['line_energy']), 2e-12, 'source/medium/line balance')
    name = 'research_v4/' + checkpoint(grid, parity, kind, network) + '.npz'
    ref = checked(root / name, catalog[name])
    with np.load(io.BytesIO(ref), allow_pickle=False) as saved:
        pole_error = gate(abs(z-complex(saved['lambda_value'])), 2e-8, 'independent pole')
        # Phase and unit normalization only; one scalar from the excess current
        # applies unchanged to the *other* physical arrays, including both traces.
        v = saved['current']
        scale = np.vdot(v, arr['current']) / np.vdot(v,v)
        errors = {k: gate(np.linalg.norm(arr[k]-scale*saved[k])/np.linalg.norm(arr[k]),
                          3e-6, k+' complex coefficients') for k in ('current','field','incoming','outgoing')}
    return dict(grid=grid, parity=parity, kind=kind, network=network, pole=md['lambda'],
                archive_sha256=catalog[name], source=name, pole_error=pole_error, coefficients=errors,
                full_residual=float(np.linalg.norm(arr['residual'])), work=md['work'], parity_errors=symmetry,
                phase_scale=[float(scale.real), float(scale.imag)])


def check(root, evidence, selection=None):
    catalog = manifest(root)
    rows, by_key = [], {}
    cells = [selection] if selection else list(OPEN)
    for grid, parity, kind in cells:
        folder = evidence / f'{grid}_{parity}_{kind}'
        labels = ('open',) if kind == 'es' else ('open', 'mirror', 'delayed')
        for label in labels:
            row = check_mode(root, catalog, folder, grid, parity, kind, label)
            rows.append(row)
            by_key[grid, parity, kind, label] = row
        if kind == 'em':
            neutral = tomllib.loads((folder/'neutral.toml').read_text())['rows']
            wanted = {(ω,s) for ω in (.85,.87,.89,.91) for s in (1,2)}
            if len(neutral) != 8 or {(r['omega'],r['side']) for r in neutral} != wanted:
                raise ValueError('incomplete loss-operator control')
            for r in neutral:
                gate(r['gram_error'], 1e-10, 'neutral loss')
                if not np.isfinite(r['map_difference']) or r['map_difference'] <= .1:
                    raise ValueError('no significant boundary phase change')
    gaps = {}
    if selection is None:
        # Paper sign convention Δγ = γ_plus − γ_minus; not a global census.
        for grid in ('coarse','fine'):
            gaps[grid] = {}
            for kind, label in [('em','open'),('es','open'),('em','mirror'),('em','delayed')]:
                gap = by_key[grid,1,kind,label]['pole'][0] - by_key[grid,-1,kind,label]['pole'][0]
                if (kind, label) in (('em','open'), ('em','mirror')) and not gap > 0:
                    raise ValueError('lost plus-favored ranking')
                if (kind, label) in (('es','open'), ('em','delayed')) and not gap < 0:
                    raise ValueError('lost minus-favored ranking')
                gaps[grid][kind+'_'+label] = gap
    return dict(modes=rows, plus_minus_growth_gaps=gaps)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive', type=Path)
    p.add_argument('evidence', type=Path)
    p.add_argument('--case', nargs=3, metavar=('GRID','PARITY','KIND'))
    a = p.parse_args()
    selection = (a.case[0], int(a.case[1]), a.case[2]) if a.case else None
    print(json.dumps(check(a.archive, a.evidence, selection), allow_nan=False, indent=2))
