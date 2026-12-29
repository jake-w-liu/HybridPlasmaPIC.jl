# Type information at three numerical interfaces

[Tests 7/8 at 6ff814af](https://github.com/jake-w-liu/HybridPlasmaPIC.jl/actions/runs/52518943219/job/162483540358)
reported 87 findings from Base and dependencies against the limit of
86. The extra path analyzed a Boolean as an occupied Maxwellian cell.
Keeping the concrete bath type in the transport helper removed that
path. The standalone Windows package check still found 87 reports,
including other approximations that differ between environments.

The next change specifies that the vector gather writes three results,
a shock push publishes from the same kind of particle storage, and the
slab operator always takes three wave numbers. No tolerance or report
limit changed. A new JET regression analyzes the slab operator with a
3D Fourier grid of unspecified precision.

[Julia 1.13.6 and JET 0.13.7](r598jet.txt) reported zero findings
in the package and 84 in Base and dependencies. All 27 JET assertions
and [5,978 CPU checks](r598cpu.txt) passed. Both runs used one Julia
thread and one BLAS thread. The source was 050456ea with the three
contracts and regression. The isolated JET driver also analyzed the
ray conversion helper before loading the registered JET file.

```sh
julia --startup-file=no --threads=1,0 --check-bounds=yes --project=TEST_ENV test/quality/jet.jl
julia --startup-file=no --threads=1,0 --check-bounds=yes -O1 --project=TEST_ENV test/runtests.jl coupling/deposit coupling/moments coupling/shapes initial_conditions/reflecting_wall_shock models/slab_gyrokinetic_pic models/implicit_em.jl
```

Set `TEST_ENV` to an environment with the checkout and the test
dependencies. The package analysis used normal compiled modules.
With only existing compiled modules an earlier probe returned zero
external reports in under a second and was excluded.
