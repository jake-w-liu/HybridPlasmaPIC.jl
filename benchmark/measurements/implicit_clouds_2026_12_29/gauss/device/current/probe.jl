const SC = Spectral
include("esprobe.jl")
function analytic_derivative(v, dx)
    n = length(v)
    [
        sum(
            j ->
                j == i ? 0.0 : (v[j] - v[i]) * pi * (-1)^abs(i - j) / (n * dx * sinpi((i - j) / n)),
            1:n,
        ) for i = 1:n
    ]
end
function trial(n, dx, scale, small, shift, base)
    L = n * dx
    stream = ParticleSet{1,Float64}(n; q = 1, m = 0x1p79)
    stream.x[1] .= (0:n-1) .* dx
    stream.weight .= dx
    V = 2L * scale
    stream.v[1] .= V
    ctrl = ParticleSet{1,Float64}(1; q = 1, m = 0x1p79)
    ctrl.x[1][1] = (shift - 1) * dx
    ctrl.weight[1] = small * dx
    ctrl.v[1][1] = dx
    neg = deepcopy(ctrl)
    neg.q = -1.0
    neg.v[1][1] = 0
    E = ntuple(d -> SC.resident(fill(d == 1 ? base * V : 0.0, n)), 3)
    st = cuda_implicit_empic(
        (n,),
        (L,),
        SC.resident.([stream, ctrl, neg]);
        dt = 1,
        E,
        background_charge = -1,
        mobile = (true, true, false),
    )
    init!(st)
    step!(st)
    s = SC.snapshot(st)
    dr = s.fields.rho - s.opening.fields.rho
    jc = s.fields.J[1]
    exact = maximum(abs, dr + analytic_derivative(jc, dx))
    gauss = maximum(abs, analytic_derivative(s.fields.E[1], dx) - s.fields.rho)
    return (;
        n,
        dx,
        scale,
        small = small / eps(),
        shift,
        base,
        V,
        rho = dr ./ eps(),
        J = (jc .- V) ./ eps(),
        E1 = (s.fields.E[1] .- V * (base - 1)) ./ eps(),
        reported = s.latest.continuity / eps(),
        actual = exact / eps(),
        g = s.latest.gauss / eps(),
        actual_g = gauss / eps(),
        amp = s.latest.ampere / eps(),
    )
end
function scan()
    println(
        "Searching for violations of the documented absolute spectral constraint at 256 eps with default controls.",
    )
    flush(stdout)
    failures = Dict{String,Int}()
    passed = 0
    checked = 0
    worst = 0.0
    nbad = 0
    for n in (3, 5, 7, 9, 11, 13),
        r in (6, 5, 7, 4, 8),
        shift in (1, 2, 3),
        u in (1, 2, 3, 4, 5, 7, 9, 13, 16, 17, 19, 21, 27, 37, 59, 94),
        base in (1.0, 0.5)

        dx = 1 / 32
        scale = 2.0^r
        small = u * eps(2n * dx * scale) / dx
        checked += 1
        res = try
            trial(n, dx, scale, small, shift, base)
        catch ex
            ex isa ArgumentError || rethrow()
            failures[ex.msg] = get(failures, ex.msg, 0) + 1
            continue
        end
        passed += 1
        if res.actual > worst
            worst = res.actual
            if worst > 256.01
                @show res
                flush(stdout)
                nbad += 1
                nbad == 8 && break
            end
        end
        checked % 100 == 0 &&
            (println("checked ", checked, " passed ", passed, " worst ", worst); flush(stdout))
    end
    @show checked passed worst failures
    return (; checked, passed, worst, failures)
end
scan_result = scan()
