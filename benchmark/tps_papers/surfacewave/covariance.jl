using HybridPlasmaPIC: TPSSurface, TPSSurfaceWaves
include("io.jl")

# These are operator controls, not a formula for generating the moving poles:
# apply V to every population center first and resolve the dispersion relation.
function covariance(out)
    E=TPSSurface;f=E.MatchedFamily();pops=E._populations(f)
    publish(out) do stage
        poles,cov,zeroes=NamedTuple[],NamedTuple[],NamedTuple[]
        for k in (-.1,-.03,.03,.1)
            pole=E.surface_pole(f,k);sy=k*sqrt(1-f.U^2)
            normal,time=E._normal_rule(k,64),E._rule(128)
            for flow in (-.12,.07)
                moved=[(w,u+flow,sx) for (w,u,sx) in pops]
                l,h=E._solve(moved,sy,k,32,64,20),E._solve(moved,sy,k,64,128,20)
                push!(poles,(;k,flow,rest_r=real(pole.omega),rest_i=imag(pole.omega),shifted_r=real(h.omega),shifted_i=imag(h.omega),h.residual,refinement=abs(h.omega-l.omega)))
                for z in (.74-.02im,.82-.01im,.78+.02im)
                    rest=first(E._denominator(pops,sy,k,z,normal,time))
                    shifted=first(E._denominator(moved,sy,k,z+k*flow,normal,time))
                    push!(cov,(;k,flow,z_r=real(z),z_i=imag(z),rest_r=real(rest),rest_i=imag(rest),shifted_r=real(shifted),shifted_i=imag(shifted)))
                end
            end
        end
        for (U,d) in ((0.,.9),(.65,0.)), k in (.1,-.1)
            fam=E.MatchedFamily(;U,d); r=E.surface_pole(fam,k);a=TPSSurfaceWaves.surface_coefficients(fam)
            push!(zeroes,(;U,d,k,omega_r=real(r.omega),gamma=imag(r.omega),r.residual,r.refinement,A1_r=real(a.A1),A1_i=imag(a.A1)))
        end
        table(joinpath(stage,"boost_poles.csv"),poles);table(joinpath(stage,"boost_denominators.csv"),cov);table(joinpath(stage,"zero_spread_or_drift.csv"),zeroes)
    end
end

if abspath(PROGRAM_FILE)==@__FILE__
    covariance(only(ARGS))
end
