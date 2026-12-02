"""Compare newly generated coarse/fine complex fields on a common physical mesh.

Piecewise DG functions must not be compared by matching coefficient indices or
interpolating at shared cell centers. Gauss integration on the union of the DG
breakpoints integrates every product here exactly, up to floating-point error.
No release data, frequencies or external profiles enter this comparison.
"""
import argparse
import json
from pathlib import Path
import tomllib
import numpy as np
from numpy.polynomial.legendre import leggauss, legvander
from verify import vector, gate


def sample(coeff, nodes):
    comp, n, deg1 = coeff.shape
    dx = 32 / n
    cell = np.floor((nodes+16)/dx).astype(int)
    xi = 2*(nodes+16)/dx - 2*cell-1
    basis = legvander(xi, deg1-1)*np.sqrt((2*np.arange(deg1)+1)/dx)
    return np.einsum('cqd,qd->cq', coeff[:, cell, :], basis)


def compare(evidence, parity, kind, network):
    edges = np.unique(np.concatenate([np.linspace(-16.,16.,n+1) for n in (24,32)]))
    h = np.diff(edges)/2
    u, v = leggauss(10)
    nodes, weights = (a.reshape(-1) for a in (edges[:-1,None]+h[:,None]*(1+u), h[:,None]*v))
    fields, currents, poles = [], [], []
    for grid, n, degree in [('coarse',24,5),('fine',32,7)]:
        prefix = evidence/f'{grid}_{parity}_{kind}'/network
        meta = tomllib.loads((prefix/'mode.toml').read_text())
        if (meta['grid'], meta['parity'], meta['electrostatic'],meta['r_X'],meta['tau_X']) != (
                grid,parity,kind=='es',{'open':0.,'mirror':-.9,'delayed':-.9}[network],1.78 if network=='delayed' else 0.):
            raise ValueError('incorrect refinement cell')
        z = complex(*meta['lambda']); poles.append(z)
        m = n*(degree+1)
        for output, name, nc in [(fields,'field',5),(currents,'current',3)]:
            coeff = vector(prefix/(name+'.bin'), m*nc).reshape(nc,n,degree+1)
            if nc == 5: # include Bx in the EM state, not in the stored 5-component trace
                coeff = np.concatenate([coeff[:3], (-.35j/z)*coeff[2:3], coeff[3:]])
            y = (sample(coeff,nodes)*np.sqrt(weights)).ravel()
            gate(abs(np.linalg.norm(y)/np.linalg.norm(coeff)-1),2e-12,'DG quadrature relative norm error')
            output.append(y)
    prod = np.vdot(*currents)
    if abs(prod)==0:
        raise ValueError('orthogonal current across grids')
    phase = prod/abs(prod)
    def profile(a, b):
        return dict(overlap=float(abs(np.vdot(a,b))/(np.linalg.norm(a)*np.linalg.norm(b))),
                    relative_after_common_current_phase=float(np.linalg.norm(phase*a-b)/np.linalg.norm(b)))
    return dict(parity=parity,kind=kind,network=network,
                growth_shift=float((poles[1]-poles[0]).real), frequency_shift=float((poles[1]-poles[0]).imag),
                current=profile(*currents), six_field=profile(*fields))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('evidence',type=Path);p.add_argument('--case',nargs=3,metavar=('PARITY','KIND','NETWORK'))
    a=p.parse_args()
    cases = [(int(a.case[0]),*a.case[1:])] if a.case else [
        (s,k,b) for s in (-1,1) for k,b in [('em','open'),('em','mirror'),('em','delayed'),('es','open')]]
    print(json.dumps([compare(a.evidence,*case) for case in cases],indent=2,allow_nan=False))
