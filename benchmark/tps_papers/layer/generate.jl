#!/usr/bin/env julia
# Fresh calculation only. The paper directory is deliberately not an input.
using HybridPlasmaPIC: TPSSurface as S, TPSSurfaceLayer as L
using LinearAlgebra: BLAS
using SHA: sha256

const WIDTHS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0)
const BASE = (
    h = 0.06,
    wall_points = 10,
    time_order = 4,
    time_scale = 0.75,
    velocity_order = 20,
    tail = 7.0,
    left_potential = 45.0,
    time_cutoff = 9.0,
    velocity_cutoff = 8.5,
)
const CAMPAIGNS = (
    (
        tag = "coarse",
        widths = WIDTHS,
        params = merge(BASE, (h = 0.1, wall_points = 8, time_scale = 1.0, velocity_order = 12)),
        controls = true,
    ),
    (tag = "refined", widths = WIDTHS, params = BASE, controls = true),
    (tag = "narrow", widths = (0.01, 0.03), params = BASE, controls = false),
    (
        tag = "quadrature",
        widths = (0.3,),
        params = merge(BASE, (time_scale = 0.5, velocity_order = 32)),
        controls = false,
    ),
    (
        tag = "domain",
        widths = (0.3,),
        params = merge(
            BASE,
            (tail = 10.0, left_potential = 60.0, time_cutoff = 11.0, velocity_cutoff = 10.0),
        ),
        controls = false,
    ),
)

row(io, values) = println(io, join(values, ','))

token(ell) = "ell$(round(Int,100ell))" # integer hundredths; exact on this campaign's widths

function independent_wall(out, kabs, f)
    modes = Dict{Tuple{String,Int},ComplexF64}()
    open(joinpath(out, "integral_wall.csv"), "w") do io
        println(
            io,
            "kind,sign,nq,nt,omega_r,gamma,residual,fine_nq,fine_nt,fine_omega_r,fine_gamma,fine_residual,shift",
        )
        for kind in ("correlated", "control"), sign in (1, -1)
            fam = kind == "control" ? S.MatchedFamily(p = f.p, U = f.U, d = f.d, alpha = 0) : f
            p = S.surface_pole(fam, sign * kabs; nq = 32, nt = 64)
            row(
                io,
                (
                    kind,
                    sign,
                    32,
                    64,
                    real(p.coarse_omega),
                    imag(p.coarse_omega),
                    p.coarse_residual,
                    64,
                    128,
                    real(p.omega),
                    imag(p.omega),
                    p.residual,
                    p.refinement,
                ),
            )
            modes[kind, sign] = p.omega
        end
    end
    return modes
end

function profile(out, f)
    control = S.MatchedFamily(p = f.p, U = f.U, d = f.d, alpha = 0)
    open(joinpath(out, "profile.csv"), "w") do io
        println(
            io,
            "x_over_ell,V,n_cold,n_mid,n_hot,density,current,control_density,control_current",
        )
        for y in range(-4.0, 10.0; length = 2801)
            p, q = L.equilibrium(f, y, 1.0), L.equilibrium(control, y, 1.0)
            row(io, (y, p.V, p.components..., p.density, p.current, q.density, q.current))
        end
    end
end

function figure_row(io, level, ell, source, modes)
    gp, gm = (imag(modes["correlated", d]) for d in (1, -1))
    cp, cm = (imag(modes["control", d]) for d in (1, -1))
    row(io, (level, ell, source, gp, gm, cp, cm, gp / gm, cp / cm))
end

function run_width(out, poles, fig, cfg, ell, f, kabs)
    dir = mkdir(joinpath(out, cfg.tag, token(ell)))
    m = L.build_layer(ell; family = f, kabs, cfg.params...)
    n, nt, nv = length(m.basis.x), length(m.t), m.nv
    println("$(cfg.tag) ell=$ell built: n=$n nt=$nt nv=$nv table_bytes=$(m.table_bytes)")
    flush(stdout)
    open(joinpath(dir, "knots.csv"), "w") do io
        println(io, "knot")
        foreach(x -> println(io, x), m.basis.knots)
    end
    modes = Dict{Tuple{String,Int},ComplexF64}()
    for kind in (cfg.controls ? ("correlated", "control") : ("correlated",)), sign in (1, -1)
        control = kind == "control"
        p = L.layer_pole(m, sign; control)
        modes[kind, sign] = p.omega
        fam = control ? S.MatchedFamily(p = f.p, U = f.U, d = f.d, alpha = 0) : f
        open(joinpath(dir, "$(kind)_$(sign).csv"), "w") do io
            println(io, "x,V,density,current,phi_r,phi_i,ex_r,ex_i,ey_r,ey_i,c_r,c_i")
            for (i, x) in enumerate(m.basis.x)
                eq = L.equilibrium(fam, x, ell)
                ex = -transpose(L._basis(m.basis, x, 1)) * p.coefficients
                ey = im * (sign * kabs) * p.phi[i]
                row(
                    io,
                    (
                        x,
                        eq.V,
                        eq.density,
                        eq.current,
                        reim(p.phi[i])...,
                        reim(ex)...,
                        reim(ey)...,
                        reim(p.coefficients[i])...,
                    ),
                )
            end
        end
        row(
            poles,
            (
                cfg.tag,
                ell,
                kind,
                sign,
                f.p,
                f.U,
                f.d,
                kabs,
                values(cfg.params)...,
                n,
                nt,
                nv,
                m.table_bytes,
                reim(p.omega)...,
                reim(p.residual)...,
                p.equation_error,
                p.unscaled_error,
                p.update,
                p.evaluations,
                L.sheet_current(fam, ell),
            ),
        )
        flush(poles)
        println("$(cfg.tag) ell=$ell $kind $sign omega=$(p.omega) rel_eq=$(p.equation_error)")
        flush(stdout)
    end
    cfg.controls && ell > 0 && figure_row(fig, cfg.tag, ell, "layer", modes)
    flush(fig)
end

function generate(path)
    out = abspath(path)
    (ispath(out) || islink(out)) && error("need NEW output directory: $out")
    isdir(dirname(out)) || error("missing parent for $out")
    Threads.nthreads() == BLAS.get_num_threads() == 1 ||
        error("one Julia and one BLAS thread required")
    # Keep incomplete runs visible, not reusable: verifier requires every case
    # and the final receipt. Never delete a failed calculation's evidence.
    mkdir(out)
    println("Julia $(VERSION) | BLAS $(BLAS.get_config()) | Julia/BLAS threads=1/1")
    kabs, f = 0.1, S.MatchedFamily(p = 2, U = 0.65, d = 0.9, alpha = 1)
    profile(out, f)
    wall = independent_wall(out, kabs, f)
    open(joinpath(out, "poles.csv"), "w") do poles
        row(
            poles,
            (
                "campaign",
                "ell",
                "kind",
                "sign",
                "p",
                "U",
                "d",
                "kabs",
                keys(BASE)...,
                "n",
                "nt",
                "nv",
                "table_bytes",
                "omega_r",
                "gamma",
                "border_r",
                "border_i",
                "equation_error",
                "unscaled_error",
                "update",
                "evaluations",
                "sheet_current",
            ),
        )
        open(joinpath(out, "fig6.csv"), "w") do fig
            println(
                fig,
                "level,ell,source,gamma_plus,gamma_minus,control_plus,control_minus,ratio,control_ratio",
            )
            figure_row(fig, "refined", 0.0, "specular_integral", wall)
            for cfg in CAMPAIGNS
                mkdir(joinpath(out, cfg.tag))
                for ell in cfg.widths
                    @time run_width(out, poles, fig, cfg, ell, f, kabs)
                    GC.gc(true) # no simultaneous widths or resolutions
                end
            end
        end
    end
    open(joinpath(out, "generated.sha256"), "w") do io
        for (root, _, files) in walkdir(out), name in sort(files)
            name == "generated.sha256" && continue
            path = joinpath(root, name)
            println(io, bytes2hex(open(sha256, path)), "  ", relpath(path, out))
        end
    end
    println("completed fresh native Julia layer calculation in $out")
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("usage: generate.jl NEW_OUTPUT_DIR")
    generate(only(ARGS))
end
