"""Emit the exact minimum release count, or −1 if the balances are impossible."""

from itertools import product
import sys


def advance(states):
    next_states = {}
    for (pending, prior), used in states.items():
        for x in range(4 - prior):
            for y in range(4 - prior - x):
                dose = (x,) * 3 + (y,) * 3
                full = tuple(u + v for u, v in zip(pending, dose))
                choices = [(0, value) if value else (0,) for value in full]
                for balances in product(*choices):
                    released = sum(a != b for a, b in zip(full, balances))
                    key = balances, prior + x + y
                    cost = used + released
                    next_states[key] = min(next_states.get(key, cost), cost)
    return next_states


# Two rings of three sectors with nonnegative integer doses. The sum
# of the two per-sector supplies can reach three. Try every subset of
# full releases at each boundary, including when the new dose is zero.
states = {((0,) * 6, 0): 0}
for steps in range(5):
    print(steps, len(states), file=sys.stderr)
    for balances in product(range(4), repeat=6):
        for supply in range(4):
            cost = states.get((balances, supply), -1)
            print(steps, 3 * supply, cost, *balances)
    states = advance(states)
