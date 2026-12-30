"""Build the 4/8 substep companion to mixed.py. Reuse every physical gate."""
from pathlib import Path
import mixed as m

with Path(__file__).with_name("mixed_fine.bin").open("wb") as stream:
    m.write(stream, m.X, m.U, m.W, m.Q, m.M, m.E0, m.B0)
    for order in (1, 2, 3):
        for count in (4, 8):
            m.experiment(stream, order, count)
