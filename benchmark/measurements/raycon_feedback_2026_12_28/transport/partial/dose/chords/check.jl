using Test, LinearAlgebra, FFTW, HybridPlasmaPIC
@assert startswith(pathof(HybridPlasmaPIC), pwd())
BLAS.set_num_threads(1)
FFTW.set_num_threads(1)
@show VERSION pathof(HybridPlasmaPIC) Threads.nthreads() BLAS.get_num_threads() FFTW.get_num_threads()
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
const R = H.Raycon
const P = R.cmod_parameters()
const U = PlasmaUnits(1e20, 1.0, P.cnst.mp, P.cnst.e, 4e-7pi, P.cnst.c)
const M = ToroidalAnnulusGrid((3, 5, 3); R0 = 2, r_inner = 1 / 4, r_outer = 1 / 2, T = Float64)
function transfer(delayed; shift = 0.0, thin = false, dim = false, slight = false)
    sigma = [0.0, 1.0, 2.0, 3.0]
    dep = zeros(3, 4)
    j = delayed ? 4 : 2
    dep[:, j:end] .= [1 / 16, 1 / 8, 1 / 4]
    if thin
        dep[:, j:end] .= nextfloat(0.0)
    end
    status = :end_of_span
    z = [2.31 2.36 2.9 2.93; 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0]
    rays = [(; sigma, y = z, status, parent = 0)]
    lnP = shift .+ [0, -log(2), -log(2), -log(2) - (slight ? 0.04 : 0.0)]
    amplitude = [(; sigma, y = z, status, dep, lnP)]
    return dim ? (; rays, amplitude) : (; rays, amplitude, conversions = [])
end
function check(data; name, valid)
    count = 0
    for deposition in (:midpoint, :resolved)
        cfg = (
            receivers = ((ray_species = 2,), (ray_species = 3,)),
            launch_power = Q(1),
            calibration = Q(1),
        )
        for (id, prepare) in enumerate((
            t -> raycon_annulus_heating(
                M,
                P,
                t;
                electron_species = 1,
                electron_power = 3,
                deposition,
            ),
            t -> raycon_annulus_ion_heating(
                M,
                U,
                P,
                t;
                ion_species = 2,
                population = 1,
                ion_power = 1,
                deposition_scale = 1,
                deposition,
            ),
            t -> H._tah_joint_ion_ray_maps(M, P, t, cfg, deposition),
        ))
            try
                result = prepare(data)
                println((;
                    name,
                    id,
                    deposition,
                    delivered = id == 3 ? result[2].receivers : Float64(result.annulus_power),
                ))
                count += 1
            catch err
                if valid || !occursin("segment tube power loss", sprint(showerror, err))
                    rethrow()
                end
            end
        end
    end
    println((; name, valid, count))
    @test count == (valid || only(ARGS) == "before" ? 6 : 0)
end
@testset "Recorded tube loss is local to the absorbing chord" begin
    check(transfer(false); name = :correct, valid = true)
    check(transfer(true); name = :late, valid = false)
    check(transfer(true; slight = true); name = :delayed, valid = false)
    check(transfer(false; shift = -800.0, thin = true); name = :subnormal, valid = false)
    check(transfer(true; dim = true); name = :standalone, valid = true)
end
