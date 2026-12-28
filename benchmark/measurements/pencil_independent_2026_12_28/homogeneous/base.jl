using HybridPlasmaPIC, LinearAlgebra, Test, FFTW
const H = HybridPlasmaPIC
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
@assert VERSION == v"1.13.5" && Threads.nthreads() == BLAS.get_num_threads() == 1
@show VERSION Threads.nthreads() BLAS.get_num_threads()
const Q = Rational{BigInt}
signal(x...) = (println(x...); flush(stdout))
angular(a, b) = abs(mod(a - b + π, 2π) - π)
wraperror(a, b, L) = abs(mod(a - b + L / 2, L) - L / 2)
function report(st)
    r = st.last_report
    hasproperty(r, :solve) ? r.solve : r
end
function ledger(st)
    r = report(st)
    @test r.energy_change == r.delta_kinetic + r.delta_field == sum(r.defects)
    @test r.continuity ≤ sum(Q, st.constraint_tolerances) &&
          r.gauss ≤ sum(Q, st.constraint_tolerances)
    if hasproperty(r, :exact_residuals)
        @test maximum(r.exact_residuals) ≤ Q(r.tolerance)
        @test iszero(r.defects[2]) && iszero(r.curl_adjoint_work)
    else
        @test maximum((r.velocity_residual, r.electric_residual, r.magnetic_residual)) ≤ r.tolerance
        @test r.magnetic_divergence ≤ sum(Q, st.constraint_tolerances)
    end
    return r
end
