"""Render all six surface figures from fresh Julia tables. No archive or solver imports."""
import argparse
import hashlib
import io
import json
import tempfile
from pathlib import Path

if __package__:
    from ..run_io import publish_directory
else:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from run_io import publish_directory

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def require(test, message):
    if not test:
        raise ValueError(message)


class Tables:
    def __init__(self, waves, peak, layer):
        self.roots = {k: p.resolve(strict=True) for k, p in
                      [('waves', waves), ('peak', peak), ('layer', layer)]}
        self.hashes = {}

    def load(self, name, count=None, matrix=False):
        kind, rel = name.split('/', 1)
        path = self.roots[kind] / (rel + '.csv')
        require(path.resolve(strict=True) == path, f'expected a local table: {path}')
        blob = path.read_bytes()
        self.hashes[name + '.csv'] = hashlib.sha256(blob).hexdigest()
        if matrix:
            a = np.loadtxt(io.BytesIO(blob), delimiter=',')
            require(np.isfinite(a).all(), f'nonfinite values: {name}')
        else:
            a = np.genfromtxt(io.BytesIO(blob), names=True, delimiter=',', dtype=None,
                              encoding='utf-8', ndmin=1)
            text_fields = {'level', 'source'} if name == 'layer/fig6' else set()
            require(a.size and a.dtype.names and all(a[k].dtype.kind in 'iuf' and np.isfinite(a[k]).all()
                    for k in set(a.dtype.names) - text_fields), f'invalid numeric table: {name}')
        require(count is None or len(a) == count, f'incomplete rows in {name}')
        return a


def series(rows, n, **values):
    for key, value in values.items():
        rows = rows[rows[key] == value]
    require(len(rows) == n if n is not None else len(rows) >= 2, f'incomplete series: {values}')
    return rows


def increasing(x):
    require(len(x) > 1 and np.all(np.diff(x) > 0), 'duplicate or unordered abscissa')
    return x


def coordinates(x, expected, name):
    # Compare every prescribed plotting abscissa, allowing only roundoff in
    # Julia/Python grid construction (including subtraction of t0 for lag).
    expected = np.asarray(expected)
    increasing(x)
    require(x.shape == expected.shape and np.allclose(x, expected, rtol=0,
            atol=8*np.finfo(float).eps*np.max(np.abs(expected))), f'wrong {name} coordinates')
    return x


def growing_branch(g, angle):
    z = series(g, None, angle=angle)
    # The final plotted point is a *solved* marginal between adjacent mesh
    # points. The count is an output; don't pin it to a saved root count.
    upper = {60: .0014, 75: .0026, 90: .0035}[angle]
    mesh = np.r_[np.geomspace(2.5e-6, 2.5e-5, 25), np.linspace(2.5e-5, upper, 161)[1:]]
    n = len(z)-1
    require(2 <= n < len(mesh) and not np.any(z['marginal'][:-1]) and z['marginal'][-1] == 1,
            'missing growing mesh or solved marginal endpoint')
    coordinates(z['K'][:-1], mesh[:n], 'growing branch K')
    require(z['K'][-2] < z['K'][-1] < mesh[n], 'marginal K outside solved bracket')
    return z


def new_panels(n, titles, xlabels, ylabels):
    fig, axes = plt.subplots(1, n, figsize=(3.7*n, 3.4), layout='constrained')
    for label, ax, title, x, y in zip('abc'[:n], axes, titles, xlabels, ylabels, strict=True):
        ax.set(title=f'({label}) {title}', xlabel=x, ylabel=y)
    return fig, axes


def figures(t):
    """Yield figure names and artists; the plot uses only columns read from the named inputs."""
    w = lambda f, *a: t.load('waves/' + f, *a)
    p = lambda f, *a: w('panels/' + f, *a)
    m = w('equilibrium/marginals', 401)
    v = coordinates(m['v'], np.linspace(-3.5, 3.5, 401), 'velocity')
    delta = t.load('waves/equilibrium/joint_difference', matrix=True)
    require(delta.shape == (len(v), len(v)), 'joint distribution grid does not match marginals')
    red, blue, gray = '#ad4935', '#245b83', '#60666b'
    f, ax = new_panels(3, ['Joint difference', 'Cartesian marginals', 'Conditional tangential velocity'],
                       ['$v_x/v_0$', '$v/v_0$', '$v_x/v_0$'], ['$v_y/v_0$', 'Density', '$J(v_x)$'])
    lim = np.abs(delta).max()
    im = ax[0].pcolormesh(v, v, delta.T, cmap='RdBu_r', vmin=-lim, vmax=lim,
                          rasterized=True, shading='auto')
    ax[0].set_aspect('equal'); f.colorbar(im, ax=ax[0], shrink=.8)
    for k, label, color, marker in [('normal', '$f_x=f_z$', blue, 'o'), ('parallel', '$f_y$', red, 's')]:
        ax[1].plot(v, m[k], color=color, label=label)
        ax[1].plot(v[8::24], m['control_'+k][8::24], marker, ms=3, mfc='white', color=color,
                   label='control' if k == 'normal' else None)
    ax[2].plot(v, m['current'], color=blue, label='Correlated')
    ax[2].plot(v, m['control_current'], '--', color=gray, label='Control')
    yield 'fig1_distribution', f

    es = p('fig2a_3c_electrostatic', 60)
    bulk = p('fig2b_oblique', 36); h = p('fig2c_hierarchy', 7)
    f, ax = new_panels(3, ['Surface splitting', 'Oblique bulk splitting', 'Moment hierarchy'],
                       ['$|k|v_0/\\omega_p$', '$Kv_0/\\omega_p$', 'Highest matched degree'],
                       ['Splitting magnitude / $\\omega_p$', '$|\\Delta\\omega_r|/\\omega_p$', 'Surface coefficient'])
    coordinates(es['k'], np.geomspace(.001, .15, 60), 'surface k')
    for key, lab, color in [('r', '$|\\Delta\\omega_r|$', blue), ('gamma', '$|\\Delta\\Gamma|$', red)]:
        ax[0].loglog(es['k'], abs(es['split_'+key]), color=color, label=lab)
        ax[0].loglog(es['k'], abs(es['asymptote_'+key]), '--', color=color,
                     label='$k^2$ asymptotes' if key == 'r' else None)
    ax[1].loglog(coordinates(bulk['K'], np.geomspace(.008, .12, 36), 'oblique K'), abs(bulk['splitting']), label='45°')
    ax[1].loglog(bulk['K'], abs(bulk['asymptote']), '--', label='$K^5$ asymptote')
    require((h['damping'] > 0).all(), 'nonpositive damping coefficient on logarithmic axis')
    ax[2].semilogy(coordinates(h['degree'], np.arange(4, 17, 2), 'moment degree'), h['magnitude'], 'o-', label='$|A_1|$')
    ax[2].semilogy(h['degree'], h['damping'], 's-', label=r'$\mathrm{Im}\,A_1$')
    ax[2].set_xticks(h['degree'])
    yield 'fig2_hierarchy', f

    sp = w('longitudinal/spectrum', 7200)
    signal = p('fig3b_signal', 7203); sy = p('fig3b_pole_symbols', 21); tm = p('fig3c_maxwell', 6)
    f, ax = new_panels(3, ['Reflection loss', 'Post-pulse field', 'Retardation'],
                       ['$\\omega/\\omega_p$', '$t\\omega_p-80$', '$|k|v_0/\\omega_p$'],
                       [r'$-\mathrm{Im}\,r$', 'Normalized amplitude', '$\\Gamma_+/\\Gamma_-$'])
    for a, s, lab, color in [(1, 1, '$+k$', red), (1, -1, '$-k$', blue), (0, 1, 'Control', gray)]:
        z = series(sp, 1200, alpha=a, k=.1*s)
        ax[0].plot(coordinates(z['omega'], np.linspace(.66, .95, 1200), 'frequency'), z['loss'], color=color, ls='-' if a else '--', label=lab)
        z = series(signal, 2401, alpha=a, sign=s); mark = series(sy, 7, alpha=a, sign=s)
        ax[1].semilogy(coordinates(z['lag'], np.linspace(0, 120, 2401), 'signal lag'), z['amplitude'], color=color, label=lab)
        ax[1].semilogy(coordinates(mark['lag'], np.arange(0, 121, 20), 'symbol lag'), mark['amplitude'], 'o', ms=3, mfc='white', color=color,
                       label='Pole decay' if lab == '$+k$' else None)
    ax[2].plot(es['k'], es['es_ratio'], label='Electrostatic')
    ax[2].plot(coordinates(tm['k'], [.03, .045, .06, .075, .1, .12], 'Maxwell k'), tm['tm_ratio'], 'o', mfc='white', label='Maxwell')
    ax[2].axhline(1, ls='--', color=gray, label='Reciprocity')
    yield 'fig3_response', f

    a = p('fig4a_alpha', 21); spread = p('fig4b_spread', 76)
    f, ax = new_panels(2, ['Correlation at fixed marginals', 'Normal-temperature spread'],
                       ['Correlation amplitude $\\alpha$', 'Spread $d$'],
                       ['$10^3\\,\\Delta\\Gamma/\\omega_p$', '$\\Gamma_+/\\Gamma_-$'])
    ax[0].plot(coordinates(a['alpha'], np.linspace(-1, 1, 21), 'correlation'), a['times_1000'], 'o-', ms=3)
    for u in (.25, .5, .65, .7):
        z = series(spread, 19, U=u)
        ax[1].plot(coordinates(z['d'], np.linspace(.05, .95, 19), 'spread'), z['ratio'], label=f'$U={u:g}$')
    z = series(spread, 1, U=.65, d=.9)
    ax[1].plot(z['d'], z['ratio'], 'o', mfc='white', color=blue, label='Principal state')
    yield 'fig4_parameters', f

    g = p('fig5a_growth'); peak = t.load('peak/local_peak', 1); time = w('stability/timescales', 401)
    require(set(g['angle']) == {60, 75, 90}, 'incomplete set of growing branches')
    f, ax = new_panels(2, ['Detected bulk branches', 'Surface decay and bulk growth'],
                       ['$Kv_0/\\omega_p$', '$t\\omega_p$'], ['$10^4\\gamma/\\omega_p$', 'Amplitude / initial'])
    for angle in (60, 75, 90):
        z = growing_branch(g, angle)
        ax[0].semilogx(z['K'], z['times_10000'], label=f'{angle}°')
    [r] = peak
    require(r['left_K'] <= r['peak_K'] <= r['right_K'] and
            r['left_angle'] <= r['angle'] <= r['right_angle'] and
            r['peak_growth'] >= r['sampled_growth'] > 0, 'invalid local peak bracket')
    coordinates(time['t'], np.linspace(0, 220, 401), 'timescale')
    ax[0].plot(peak['peak_K'], 1e4*peak['peak_growth'], 'o', mfc='white', color=red, label='Fastest detected')
    for k, lab, color in [('plus', '$+k$', red), ('minus', '$-k$', blue), ('bulk', 'Bulk', gray)]:
        ax[1].semilogy(time['t'], time[k], color=color, label=lab)
    yield 'fig5_timescales', f

    prof = t.load('layer/profile', 2801); z = t.load('layer/fig6', 13)
    ref, coarse = (series(z, n, level=level) for level, n in [('refined', 7), ('coarse', 6)])
    ref = ref[np.argsort(ref['ell'])]; coarse = coarse[np.argsort(coarse['ell'])]
    require(ref['ell'][0] == 0 and ref['source'][0] == 'specular_integral' and
            (ref['source'][1:] == 'layer').all() and (coarse['source'] == 'layer').all() and
            np.array_equal(ref['ell'][1:], coarse['ell']), 'wrong integral or mesh-refinement series')
    f, ax = new_panels(3, ['Equilibrium layer', 'Damping by direction', 'Mesh refinement'],
                       ['$x/\\ell$', '$\\ell\\omega_p/v_0$', '$\\ell\\omega_p/v_0$'],
                       ['Normalized density or particle flux', '$\\Gamma/\\omega_p$', '$\\Gamma_+/\\Gamma_-$'])
    coordinates(prof['x_over_ell'], np.linspace(-4, 10, 2801), 'layer profile')
    coordinates(ref['ell'], [0., .1, .2, .3, .5, .7, 1.], 'layer width')
    sample = prof[slice(200, 2201, 4)]
    for k, lab, color in [('density', '$n_e/n_0$', blue), ('current', '$j_y/(n_0v_0)$', red)]:
        ax[0].plot(increasing(sample['x_over_ell']), sample[k], color=color, label=lab)
    for k, lab, color in [('gamma_plus', '$+k$', red), ('gamma_minus', '$-k$', blue), ('control_plus', 'Control', gray)]:
        ax[1].plot(increasing(ref['ell']), ref[k], 'o-', color=color, mfc='white', ms=4, label=lab)
    ax[2].plot(ref['ell'], ref['ratio'], 'o-', mfc='white', label='Refined')
    ax[2].plot(increasing(coarse['ell']), coarse['ratio'], 'x', color=red, label='Coarse')
    ax[2].plot(ref['ell'], ref['control_ratio'], '--', color=gray, label='Control')
    yield 'fig6_smooth', f


def render(waves, peak, layer, requested):
    t = Tables(waves, peak, layer)
    out = requested.parent.resolve(strict=True) / requested.name
    require(not out.exists() and not out.is_symlink(), f'choose a new output directory: {out}')
    require(not any(out.is_relative_to(root) for root in (*t.roots.values(), Path(__file__).resolve().parents[3])),
            'output must be outside the input trees and package')
    with tempfile.TemporaryDirectory(dir=out.parent) as temp, plt.rc_context({'legend.fontsize': 8}):
        stage = Path(temp); products = {}; previous_figures = set(plt.get_fignums())
        try:
            for name, fig in figures(t):
                for ax in fig.axes:
                    if ax.get_legend_handles_labels()[1]:
                        ax.legend(frameon=False)
                f = stage / (name + '.pdf')
                fig.savefig(f, metadata={'Title': name, 'CreationDate': None, 'ModDate': None})
                products[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()
                plt.close(fig)
            receipt = {'schema': 'tps-surface-figures/1', 'scope': 'rendering of native tables; not a solver or archive comparison',
                       'numpy': np.__version__, 'matplotlib': matplotlib.__version__,
                       'renderer_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                       'input_sha256': t.hashes, 'pdf_sha256': products}
            (stage/'receipt.json').write_text(json.dumps(receipt, indent=2, allow_nan=False) + '\n')
            publish_directory(stage, out)
        finally:
            for number in set(plt.get_fignums()) - previous_figures:
                plt.close(number)
    return receipt


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('waves', 'peak', 'layer', 'new_output'):
        ap.add_argument(name, type=Path)
    args = ap.parse_args()
    render(args.waves, args.peak, args.layer, args.new_output)
