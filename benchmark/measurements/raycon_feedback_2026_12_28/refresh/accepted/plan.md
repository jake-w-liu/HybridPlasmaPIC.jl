# Repeat both long histories after the amplitude span and cost changes

Compare `c12fad74` to `5f2353e4` with the A180 reader checks and
the removal of duplicate endpoint and reservoir work. Keep the
[128-step design](../../plan.md) including the alternating A1 B1 B2 A2
A3 B3 sequence and both 1.5 screens. Run one thread in a fresh Julia
process for each sample. Check every 32-step record across all six
histories plus the first older control from `aacbb617`. Continue both
formats from step 96. Recheck the three-population source with the
first project as writer and the second as reader. Keep all flags.
