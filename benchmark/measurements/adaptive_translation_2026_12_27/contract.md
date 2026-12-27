# Periodic translations on the adaptive Yee mesh

The baseline is `fbbb5acd5948ddc949606d3068312603d311edcd`. Use Julia
1.13.5 on the Windows NVIDIA workstation with one Julia thread, one BLAS
thread and a separate environment pointing at each source tree.

For a Cartesian mesh periodic in x, y and z, a translation by a whole
number of cells that preserves refinement and material must commute with
the discrete field and particle operators. Compare corresponding physical
edges, faces and nodes by their coordinates, orientation and size.
Use exact equality for the rational maps and their rounded CPU results.

1. Translate one straight trajectory with charge 1 in a periodic 2³ box
   with unit cell widths. Include both a diagonal and a path off the fan
   boundaries. Translate the field too and check the impulse, endpoint
   charge, electric work, and electric and magnetic gathers.
2. Refine all odd x slabs on a 4×2×2 base. Repeat the checks under shifts
   by two x cells and one y or z cell, including a crossing. Compare a
   single-rate Maxwell evolution of a transverse periodic wave and a
   level-dependent evolution with a uniform initial magnetic field.
   Check the original Gauss and energy tests separately. The level split
   has an existing time error even for a uniform field.
3. A wrong tree root, a global neighbour order or a global order of
   reference faces can independently break these checks. Keep the old
   ordering as a versioned restart control. Exercise old raw and archive
   files from a fresh process through a further accepted operation.
4. Compare setup, complete steps, reading, writing, allocation and process
   high-water marks on the same inputs. Retain the small samples and
   failures. They give no production speed estimate. Keep all existing
   numerical and resource limits.

The changes concern the local electric mass matrix, Whitney and
Raviart–Thomas extensions and every caller that rebuilds that geometry.
Physical states, pending phases, previous work, the fixed clock and the
configured policy must survive replay. A failed restore must leave the
destination unchanged.
