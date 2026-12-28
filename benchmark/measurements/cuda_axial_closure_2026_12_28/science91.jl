include("cam_probe91.jl")
function pressure_check91()
    for n in (7, 8), law in (IsothermalElectrons(0.25), PolytropicElectrons(0.5, 2.0, 2.0))
        co = cospi.(2 .* (0:n-1) ./ n)
        si = sinpi.(2 .* (0:n-1) ./ n)
        rho = 1 .+ co / 8
        p = ions91(n; weights = rho)
        st = init!(build91(law, n; p))
        s = snap91(st)
        @test s.fields.n == rho
        @test s.fields.pe ≈ (law isa IsothermalElectrons ? rho / 4 : rho .^ 2 / 8) rtol = 4eps() atol =
            0
        acceleration = (2π / n / 32) .* si
        law isa IsothermalElectrons && (acceleration ./= rho)
        @test maximum(abs, s.fields.E[1] .- acceleration) < 2e-15
        @test abs(sum(s.fields.n .* s.fields.E[1])) < 2e-15
        @test st === step!(st; dt = 0)
        @test isequal(snap91(st), s)
        @test_throws ArgumentError step!(st; dt = nextfloat(0.0))
        @test isequal(snap91(st), s)
    end
    for sign in (1, -1)
        p = ions91(4; weights = fill(ldexp(1.0, sign * 550), 4))
        law = PolytropicElectrons(ldexp(1.0, -sign * 600), ldexp(1.0, -sign * 100), 2.0)
        st = init!(build91(law, 4; p, coeff = (nfloor = 0x1p-650,)))
        @test snap91(st).fields.pe == fill(ldexp(1.0, sign * 700), 4)
    end
end
function decay_check91()
    for n in (7, 8),
        side in (1.0, -1.0),
        shape in (CIC(), TSC()),
        (η, ηH) in ((0.125, 0.0), (0.0, 0.125), (0.125, 0.125))

        k = 2π / n
        B = (zeros(n), cospi.(2 .* (0:n-1) ./ n) / 8, side .* sinpi.(2 .* (0:n-1) ./ n) / 8)
        law = shape isa CIC ? IsothermalElectrons(0.0) : PolytropicElectrons(0.0, 0.75, 2.0)
        st = init!(build91(law, n; B, shape, dt = 1 / 32, coeff = (; η, ηH), NB = 2))
        r = -k^2 * (η + ηH * k^2)
        a = 1.0
        for h in (1 / 32, 1 / 128, 3 / 128)
            step!(st; dt = h)
            z = h * r / 2
            a *= (1 + z + z^2 / 2 + z^3 / 6 + z^4 / 24)^2
        end
        s = snap91(st)
        @test maximum(maximum(abs, s.fields.B[d] - a * B[d]) for d = 2:3) < 2e-14
        @test abs(a - exp(r * s.time)) < 1e-12
        @test maximum(maximum(abs, x) for x in only(s.species).v) < 2e-14
        @test iszero(maximum(abs, s.fields.J[1]))
        @test s.last_dissipation.axial_field == 0.0
    end
    n = 8
    mode = Float64[(-1)^i for i = 1:n]
    st = init!(
        build91(
            IsothermalElectrons(0.5),
            n;
            B = (zeros(n), mode, mode / 4),
            coeff = (η = 0.125, ηH = 0.125),
        ),
    )
    old = snap91(st)
    s = snap91(step!(st))
    @test s.fields.B == old.fields.B
    @test all(x -> all(iszero, x), s.fields.J)
    @test_throws ArgumentError step!(st; dt = 1.0)
    @test isequal(snap91(st), s)
    st = init!(
        build91(
            IsothermalElectrons(0.5),
            n;
            B = (fill(100.0, n), zeros(n), zeros(n)),
            coeff = (η = 0.125,),
        ),
    )
    old = snap91(st)
    @test_throws "mixed RK4 bound" step!(st; dt = 0.1)
    @test isequal(snap91(st), old)
end
function heat_check91()
    n = 8
    mode = Float64[(-1)^i for i = 1:n]
    law = FieldAlignedConductingElectrons(2.0; κ_parallel = 1 / 32, κ_perpendicular = 1 / 8)
    B = (ones(n), fill(0.5, n), fill(0.25, n))
    K = (1 / 32 + (0.5^2 + 0.25^2) / 8) / (1 + 0.5^2 + 0.25^2)
    for op in (:faces, :spectral), shape in (CIC(), TSC())
        r = -(op === :faces ? 4.0 : π^2) * K
        err = Float64[]
        for m in (4, 8, 16)
            h = 1 / m
            st = init!(
                build91(law, n; shape, B, dt = h, pe = dev91(1 .+ mode / 4), heat_operator = op),
            )
            for _ = 1:m
                step!(st)
            end
            s = snap91(st)
            z = h * r
            a = (1 + z + z^2 / 2 + z^3 / 6 + z^4 / 24)^m
            @test maximum(abs, s.fields.pe .- (1 .+ a * mode / 4)) < 2e-14
            @test abs(sum(s.fields.pe) - n) < 2e-14
            @test maximum(abs, s.latest_thermal.adiabatic) < 1e-14
            ledger = cuda_hybrid_host_diagnostics(st).thermal_work
            @test abs(ledger.conduction_materialization_exact) < 1e-13
            amp = 4sum(s.fields.pe .* mode) / n
            push!(err, abs(amp - exp(r)))
        end
        orders = log2.(err[1:2] ./ err[2:3])
        println("thermal ", op, " ", shape, " err ", err, " orders ", orders)
        @test minimum(orders) > 3.8
    end
end
function acoustic91(law, n, m, continuum)
    L = 2π
    dx = L / n
    x = collect(0:n-1) * dx
    eps0 = 1e-5
    p = ions91(n; x, weights = dx * (1 .+ eps0 * cos.(x)))
    h = 1 / m
    st = init!(build91(law, n; p, L, dt = h, shape = TSC()))
    for _ = 1:m
        step!(st)
    end
    s = snap91(st)
    ions = only(s.species)
    c = continuum ? 1.0 : (0.75 + 0.25 * cos(dx))
    # TSC at nodes deposits n(0)=Cδ and gives v′=(C/4) n. A displacement transfers through the derivative of the shape, n′=−sin(dx)/dx v.
    ω = 0.5 * sqrt(continuum ? 1.0 : c * sin(dx) / dx)
    amp = sum(ions.v[1] .* sin.(x)) * 2 / (n * eps0)
    expected = 0.25 * c^2 * sin(ω * (s.time - h / 2)) / ω
    density = sum((s.fields.n .- 1) .* cos.(x)) * 2 / (n * eps0)
    nref = c * cos(ω * s.time)
    drift = abs(sum(ions.weight .* ions.v[1]))
    @test drift < 1e-12
    @test abs(sum(s.fields.n) * dx - sum(ions.weight)) < 2e-13
    @test maximum(abs, s.fields.B[2]) < 1e-14
    @test maximum(abs, s.fields.B[3]) < 1e-14
    return abs(amp - expected), abs(density - nref)
end
function acoustic_check91()
    for law in (
        IsothermalElectrons(1 / 4),
        PolytropicElectrons(1 / 2, 2.0, 2.0),
        CGLElectrons{Float64}(0x1p60, 1 / 12),
    )
        for mesh in (true, false)
            data =
                mesh ? [acoustic91(law, n, 32, true) for n in (8, 16, 32)] :
                [acoustic91(law, 16, m, false) for m in (4, 8, 16)]
            for d in (1, 2)
                err = getindex.(data, d)
                orders = log2.(err[1:2] ./ err[2:3])
                println(
                    "sound ",
                    typeof(law),
                    " ",
                    mesh ? "mesh" : "time",
                    " ",
                    d,
                    " err ",
                    err,
                    " orders ",
                    orders,
                )
                @test minimum(orders) > 1.8
            end
        end
    end
end
function workload91(st, m)
    for _ = 1:m
        step!(st)
    end
    CUDA.synchronize()
end
function cost91()
    n = 64
    for law in (IsothermalElectrons(0.25), CGLElectrons{Float64}(0x1p60, 1 / 12))
        p = ions91(4n; x = (collect(0:4n-1) .+ 0.5) / 4, weights = fill(0.25, 4n))
        st = init!(build91(law, n; p, dt = 1 / 128))
        workload91(st, 5)
        GC.gc(true)
        CUDA.synchronize()
        base = CUDA.used_memory()
        arrays = K91._ch_owned(st)
        pointers = Set(UInt(pointer(a)) for a in arrays)
        for k = 1:3
            t = CUDA.@timed workload91(st, 20)
            GC.gc(true)
            CUDA.synchronize()
            bytes = CUDA.used_memory()
            println(
                "timing ",
                typeof(law),
                " block ",
                k,
                " ms/step ",
                1000t.time / 20,
                " host B/step ",
                t.cpu_bytes / 20,
                " device B/step ",
                t.gpu_bytes / 20,
                " live before ",
                base,
                " live after ",
                bytes,
                " peak RSS ",
                Sys.maxrss(),
            )
            @test Set(UInt(pointer(a)) for a in K91._ch_owned(st)) == pointers
            @test bytes <= base + 1024^2
        end
    end
end
@testset "science91" begin
    @testset "algebraic pressure limits" pressure_check91()
    @testset "induction limits" decay_check91()
    @testset "thermal Nyquist" heat_check91()
    @testset "acoustic convergence" acoustic_check91()
    @testset "warm resources" cost91()
end
flush(stdout)
