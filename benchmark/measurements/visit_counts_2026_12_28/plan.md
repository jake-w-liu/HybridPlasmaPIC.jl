# Dense visit counters

Compare the signed charge and midpoint current operations of `d0a4ffca`
with a single storage change. At 2²² additions the Float32 upper
bound already forces exact replay. Cap Float32 and Float16 counters
there in Int32. Keep the full count in Float64. A cap cannot change
which positive-scale rows replay, since the original comparison
forces replay at either count. The separate zero-scale rule is unchanged.

Use a 4096-cell line and a 64 × 64 grid, 65,536 markers of each sign,
random speeds and positions, unit cell widths and the same seeds.
Use both precisions for CIC and TSC, and repeat a dense exactly
neutral control with one weight of 2²⁴ plus 16,384 units at one node.
Each process warms the two operations and records nine samples.
Require bitwise equality of all charge and current grids between
revisions for every warm and timed evaluation. Check median bytes
and elapsed time per operation by the original 1.5× screen. Target
a saving of at least 15,000 bytes per Float32 operation on 4096 nodes
and no extra retained arrays. Record any misses. Use one Julia
thread, one BLAS thread and fresh processes in A, B, B, A order.
