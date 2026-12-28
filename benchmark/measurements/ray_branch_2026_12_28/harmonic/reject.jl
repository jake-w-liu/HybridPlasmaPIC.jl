module RootRejection
using HybridPlasmaPIC.Raycon
p = cmod_parameters()
kw = (; s = 0.4, theta = 3.0, kr = -1000.0, kz = 0.0)
try
    @show launch_ray(p; kw...)
catch err
    @show err
end
x = map_flux(p.eq, 0.4, 3.0)
point(k) = (x.r, x.z, k * cos(3.0), -k * sin(3.0))
f(k) = Raycon._launch_determinant(Raycon._disp_core(p, point(k)...))
k = Raycon._brent(f, -1000.0, 0.0)
@show k f(-1000.0) f(0.0) f(k) dispersion_U(p, point(k)) Raycon._launch_on_surface(
    p,
    Raycon._disp_core(p, point(k)...),
    k,
)
flush(stdout)
end
