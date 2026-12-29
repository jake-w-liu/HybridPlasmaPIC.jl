# A neutral pair at each cell center. The Fourier wave has k proportional
# to (1, 1, 2), so projection changes the largest component of the residual.
const ROW_CELLS = (5, 5, 5)
const ROW_LENGTHS = (5, 5, 2.5)

# A large wave speed can turn one quantum of B into a resolved
# electric update even when an unscaled derivative rounds to zero.
function check_amplified_curls(T, n, build)
    D = length(n)
    L = ntuple(d -> T(d == 1 ? 48 : n[d]), D)
    ps = ParticleSet{D,T}[]
    tiny = nextfloat(zero(T))
    c = ldexp(one(T), T === Float32 ? 72 : 537)
    tol = 64eps(T)
    st = build(n, L, ps; c, nonlinear_atol = tol, nonlinear_rtol = 0, max_newton = 0)
    for sign in (-1, 1)
        for f in (st.fields.E..., st.fields.B...)
            fill!(parent(f), zero(T))
        end
        seed = parent(st.fields.B[2])
        seed[1:3:end] .= sign * tiny
        init!(st, ps)
        saved = copy(seed)
        peak = BigFloat(c)^2 * BigFloat(tiny) * 2big(pi) / (48sqrt(big(3)))
        h = T(0x1p-48)
        @test h * peak < tol < peak
        @test_throws ImplicitEMConvergenceError step!(st, ps, one(T))
        @test st.step[] == 0 && st.last_report === nothing && !st.busy && seed == saved
        @test step!(st, ps, h) === st
        @test iszero(st.last_report.newton_iterations)
    end
    # A rounded mean at one loses half a spacing on the second node.
    # The first node differs by much more than sqrt(eps), but the two
    # neighboring differences at that node still have an exact shift.
    st = build(n, L, ps; c = 1, nonlinear_atol = tol, nonlinear_rtol = 0)
    init!(st, ps)
    step!(st, ps, one(T))
    w = st.work
    for sign in (-1, 1)
        for u in (w.old, w.endpoint)
            fill!(u.E[3], T(sign))
            u.E[3][1:3:end] .= sign * T(1 + 1 / 1024)
        end
        w.endpoint.E[3][2:3:end] .= sign * nextfloat(one(T))
        HybridPlasmaPIC._implicit_em_midpoint!(w)
        HybridPlasmaPIC._implicit_em_line_check!(st, w.z)
        exact = -sign * eps(T) * pi / (48sqrt(3))
        @test all(x -> abs(x / exact - 1) <= 1 / 16, w.curlE[2][1:3:end])
    end
end

# A one-spacing pulse in a stored endpoint disappears from a rounded
# mean at one. Its half-amplitude derivative still enters the actual
# Maxwell row. With x unsplit on CPU pencils, every third entry starts
# an x line on either a local or a distributed grid.
function check_midpoint_curls(T, n, build)
    D = length(n)
    dx = 0x1p-10
    L = ntuple(d -> T(n[d] * (d == 1 ? dx : 1)), D)
    ps = ParticleSet{D,T}[]
    tol = 64eps(T)
    st = build(n, L, ps; c = 1, nonlinear_atol = tol, nonlinear_rtol = 0)
    d = D == 1 ? 3 : 2
    for magnetic in (false, true)
        for f in (st.fields.E..., st.fields.B...)
            fill!(parent(f), zero(T))
        end
        target = parent((magnetic ? st.fields.B : st.fields.E)[d])
        fill!(target, one(T))
        init!(st, ps)
        step!(st, ps, one(T))
        w = st.work
        cells = length(target)
        start = (d - 1 + (magnetic ? 3 : 0)) * cells
        for pulse in (prevfloat(one(T)), nextfloat(one(T)))
            w.z[(start+1):3:(start+cells)] .= pulse
            rows = if D == 1
                # The one-dimensional projection transforms even transverse
                # samples. Prescribe the stored endpoint after that transform.
                endpoint = (magnetic ? w.endpoint.B : w.endpoint.E)[d]
                endpoint[1] = pulse
                HybridPlasmaPIC._implicit_em_midpoint!(w)
                HybridPlasmaPIC._implicit_em_line_check!(st, w.z)
            else
                HybridPlasmaPIC._implicit_pic_final_residual!(w.residual, st, w.z)
            end
            exact = abs(pulse - one(T)) * pi / (6dx * sinpi(1 / 3))
            @test exact > tol
            @test rows[magnetic ? 2 : 3] ≈ exact rtol = 32eps(T)
            @test all(==(one(T)), (magnetic ? w.midpoint.B : w.midpoint.E)[d])
        end
    end
end

# On the three-point y line, a pulse has derivative ±π/(3dy sin(π/3))
# times its amplitude. A much stronger signal depending only on x has
# zero y derivative. It must not conceal a failed Maxwell equation.
function check_transverse_curls(T, n, build, paint!)
    D = length(n)
    dy = 0x1p-10
    L = ntuple(d -> T(n[d] * (d == 1 ? 0x1p52 : d == 2 ? dy : 1)), D)
    ps = ParticleSet{D,T}[]
    tol = 64eps(T)
    st = build(n, L, ps; c = 1, nonlinear_atol = tol, nonlinear_rtol = 0, max_newton = 0)
    for f in (st.fields.E[3], st.fields.B[3]), line in (1, 2), sign in (-1, 1)
        for field in (st.fields.E..., st.fields.B...)
            fill!(parent(field), zero(T))
        end
        pulse = sign * eps(T) / 16
        @assert iszero(n[2] % 3)
        data = [
            I[1] == line ? one(T) : mod1(I[2], 3) == 1 ? pulse : zero(T) for
            I in CartesianIndices(n)
        ]
        paint!(f, data)
        init!(st, ps)
        before = copy(parent(f))
        peak = abs(pulse) * pi / (3dy * sinpi(1 / 3))
        @test peak / 2 < tol < peak
        @test_throws ImplicitEMConvergenceError step!(st, ps, one(T))
        @test st.step[] == 0 && iszero(st.time[]) && st.last_report === nothing
        @test parent(f) == before && !st.busy
        @test step!(st, ps, T(1 / 2)) === st
        @test iszero(st.last_report.newton_iterations)
    end
end

# An exactly transverse electric field, magnetic field and raw current.
# Over this short positive step, even the fastest marker at offset 1/4
# stays at the same represented position. The zero-update trial meets
# the residual tolerance and all three projections are identities.
function check_transverse_trial(T, n, mine, build, paint!)
    D = length(n)
    d = D - 1
    cells = CartesianIndices(n)
    amplitude = T(4608)
    seed = [I[D] == 1 ? amplitude : zero(T) for I in cells]
    ps = [ParticleSet{D,T}(length(mine); q, m = 1) for q in (1, -1)]
    for (j, i) in enumerate(mine)
        for p in ps
            p.id[j], p.weight[j] = i, one(T)
            for k = 1:D
                p.x[k][j] = cells[i][k] - 1 + (k == d ? T(1 / 4) : zero(T))
            end
        end
        ps[1].v[d][j] = seed[i]
    end
    st = build(ps; mobile = [true, false], c = 2)
    f = st.fields
    paint!(f.E[d], seed)
    paint!(f.B[d], seed)
    local_seed = copy(parent(f.E[d]))
    init!(st, ps)
    h = T(2)^(-precision(T) - 16)
    @test step!(st, ps, h) === st
    r = implicit_em_diagnostics(st).last_report
    @test iszero(r.newton_iterations)
    @test iszero(r.gauss) && iszero(r.continuity) && iszero(r.magnetic_divergence)
    for vector in (f.E, f.B, f.Jraw, f.J)
        @test parent(vector[d]) == local_seed
    end
end

# The z derivative removes every nonconstant mode of this longitudinal
# input. The remaining mean is one third even if the first Fourier sum
# would cancel both large terms against the small one.
const DC_CELLS = (5, 5, 3)
function check_projection_dc(T, build, mine, paint!, full_grid = identity)
    cells = CartesianIndices(DC_CELLS)
    large = T(2)^(precision(T) + 5)
    seed = [(large, one(T), -large)[I[3]] for I in cells]
    third = T(1 / 3)
    empty = ParticleSet{3,T}[]
    vacuum = build(empty)
    paint!(vacuum.fields.E[3], seed)
    raw = copy(parent(vacuum.fields.E[3]))
    init!(vacuum, empty)
    @test maximum(abs, parent(vacuum.fields.E[3]) .- third) <= 4eps(T)
    # Exercise both endpoint projections on a trial, before acceptance.
    HybridPlasmaPIC._implicit_em_stage!(vacuum, empty, T(1 / 8))
    w, n = vacuum.work, length(raw)
    w.z[2n+1:3n] .= vec(raw)
    w.z[5n+1:6n] .= vec(raw)
    HybridPlasmaPIC._implicit_em_residual!(w.residual, vacuum, w.z, false)
    @test maximum(abs, w.endpoint.E[3] .- third) <= 4eps(T)
    @test maximum(abs, w.endpoint.B[3] .- third) <= 4eps(T)

    tol = 128eps(T)
    function streams(weight; shift = 0, options...)
        ps = [ParticleSet{3,T}(length(mine); q, m = 4096weight) for q in (1, -1)]
        for (j, i) in enumerate(mine)
            plane = mod1(cells[i][3] + shift, 3)
            for p in ps
                p.id[j], p.weight[j] = i, plane == 2 ? one(T) : weight
                for k = 1:3
                    p.x[k][j] = cells[i][k] - 1
                end
            end
            ps[1].v[3][j] = plane == 3 ? -one(T) : one(T)
        end
        model = build(
            ps;
            mobile = [true, false],
            c = 2,
            reduce_turns = true,
            nonlinear_atol = tol,
            nonlinear_rtol = 0,
            options...,
        )
        init!(model, ps)
        @test step!(model, ps, T(6)) === model
        return model
    end

    # Opposing streams travel two periods in six time units. The
    # midpoint and endpoint are on the same nodes as the opening and
    # the mass makes the kick smaller than half an ulp at unit speed.
    st = streams(large)
    @test parent(st.fields.Jraw[3]) == raw
    @test all(iszero, parent(st.fields.rho_np1))
    @test maximum(abs, parent(st.fields.J[3]) .- third) <= 4eps(T)
    @test maximum(abs, parent(st.fields.E[3]) .+ 2) <= 2tol
    r = implicit_em_diagnostics(st).last_report
    @test r.newton_iterations > 0 && r.electric_residual <= tol
    @test abs(r.current_work / length(cells) + 2) <= 2tol

    # At finite mass the mean velocity u+d leaves every marker just
    # to the left of its opening node after two turns. CIC moves -6d
    # of its charge left. Ampere fixes mean E and the three-point
    # inverse spectral derivative fixes the remaining field from rho.
    u = [1, 1, -1]
    next_plane(x) = circshift(x, -1)
    function plane_solution(weight)
        weights, mass = [weight, 1, weight], 4096weight
        d, E = zeros(3), zeros(3)
        for _ = 1:12
            rho = 6 .* (weights .* d .- next_plane(weights .* d))
            mean_E = -2sum(weights .* (u .+ d))
            E = mean_E .- (next_plane(rho) .- circshift(rho, 1)) ./ ((2pi / 3) * sqrt(3))
            # Gather the half field at displacement 3d for the half kick.
            d = (3 / (2mass)) .* (E .+ 3 .* d .* (E .- circshift(E, 1)))
        end
        return d, E
    end
    d, E = plane_solution(32)
    @test all(x -> -1 / 6 < x < 0, d)
    st = streams(T(32); max_jv_shrink = 0)
    r = implicit_em_diagnostics(st).last_report
    @test max(r.velocity_residual, r.electric_residual, r.magnetic_residual) <= r.tolerance == tol
    @test max(r.gauss, r.continuity, r.magnetic_divergence) <= 256eps(T)
    @test r.energy_change == sum(r.defects)
    expected = similar(st.fields.E[3])
    paint!(expected, T[E[I[3]] for I in cells])
    @test maximum(abs, parent(st.fields.E[3]) .- parent(expected)) <= 2tol
    @test maximum(abs, 6 .* parent(st.fields.J[3]) .+ parent(expected)) <= 2tol
    p, v = st.owners[1], u .+ 2d
    @test all(i -> abs(p.v[3][i] - v[cells[p.id[i]][3]]) <= 2tol, eachindex(p.id))

    # Here one ulp in the mean velocity can move enough weighted charge
    # to exceed the field tolerance. Check the physical Ampere row and
    # the three-plane current separately. A ballistic orbit is excluded
    # even when its missing kick is smaller than the velocity tolerance.
    for weight in (128, 256, 4096), shift = 0:2
        drift, field = plane_solution(weight)
        model = streams(T(weight); shift, max_jv_shrink = 0)
        report = implicit_em_diagnostics(model).last_report
        @test max(report.velocity_residual, report.electric_residual, report.magnetic_residual) <=
              report.tolerance ==
              tol
        @test max(report.gauss, report.continuity, report.magnetic_divergence) <= 256eps(T)
        @test report.energy_change == sum(report.defects)
        @test report.residual_evaluations ==
              2 + report.linear_iterations + 2report.newton_iterations + report.backtracks
        current = parent(model.fields.J[3])
        if weight < 4096
            paint!(expected, T[-field[mod1(I[3] + shift, 3)] / 6 for I in cells])
            @test maximum(abs, current .- parent(expected)) <= 2tol
        else
            # At 4096, rounding one velocity can change the deposited
            # current by thousands of epsilons. Reconstruct the axial
            # mean from the represented source on the full grid.
            planes(a) = vec(sum(BigFloat, full_grid(a); dims = (1, 2))) ./ prod(DC_CELLS[1:2])
            rho = planes(model.fields.rho_np1)
            dc = sum(planes(model.fields.Jraw[3])) / 3
            gradient = (next_plane(rho) .- circshift(rho, 1)) ./ ((2big(pi) / 3) * sqrt(big(3)))
            axial = dc .+ gradient ./ 6
            paint!(expected, T[axial[I[3]] for I in cells])
            @test maximum(abs, current .- parent(expected)) <= tol
        end
        @test maximum(abs, parent(model.fields.E[3]) .+ 6 .* current) <= tol
        mobile = model.owners[1]
        @test all(eachindex(mobile.id)) do i
            k = mod1(cells[mobile.id[i]][3] + shift, 3)
            speed = mobile.v[3][i]
            speed < u[k] && abs(speed - (u[k] + 2drift[k])) <= tol
        end
    end
end

# Adding a zero-mean axial gradient cannot change the transverse
# field. In particular a periodic x derivative sums to zero on each
# x line, including when those lines belong to different pencils.
function check_projection_planes(T, build, mine, paint!)
    cells = CartesianIndices(DC_CELLS)
    large = T(2)^(precision(T) + 5)
    small = [I[1] == 2 ? T((1, 0, -1)[I[3]]) : zero(T) for I in cells]
    seed = [small[I] + (large, 0, -large, 0, 0)[I[1]] for I in cells]
    empty = ParticleSet{3,T}[]
    st = build(empty)
    paint!(st.fields.E[1], seed)
    paint!(st.fields.E[2], small)
    raw = copy(parent(st.fields.E[1]))
    target = sum(parent(st.fields.E[2]); dims = 1)
    fill!(parent(st.fields.E[2]), zero(T))
    init!(st, empty)
    error(a) = maximum(abs, sum(parent(a); dims = 1) .- target)
    @test error(st.fields.E[1]) <= 32eps(T)
    HybridPlasmaPIC._implicit_em_stage!(st, empty, T(1 / 8))
    w, n = st.work, length(raw)
    w.z[3n+1:4n] .= vec(raw)
    HybridPlasmaPIC._implicit_em_residual!(w.residual, st, w.z, false)
    @test error(w.endpoint.B[1]) <= 32eps(T)

    # A transverse wave on an axial mode survives unchanged even if
    # division by a much larger longitudinal wave would underflow.
    huge = T(2)^(T === Float32 ? 80 : 600)
    tiny = inv(huge)
    wave = [T((1, -1, 0, 0, 0)[I[1]]) for I in cells]
    paint!(st.fields.B[2], wave)
    local_wave = parent(st.fields.B[2])
    w.z[3n+1:4n] .= huge .* vec(local_wave)
    w.z[4n+1:5n] .= tiny .* vec(local_wave)
    HybridPlasmaPIC._implicit_em_residual!(w.residual, st, w.z, false)
    @test maximum(abs, w.endpoint.B[2] ./ tiny .- local_wave) <= 32eps(T)

    # Complete turns return both the midpoint and endpoint to their
    # original nodes. The raw deposited current must remain intact.
    ps = [ParticleSet{3,T}(length(mine); q, m = 1) for q in (1, -1)]
    for (j, i) in enumerate(mine)
        for p in ps
            p.id[j], p.weight[j] = i, abs(seed[i])
            for k = 1:3
                p.x[k][j] = cells[i][k] - 1
            end
        end
        ps[1].v[1][j] = sign(seed[i])
    end
    st = build(ps; mobile = [true, false], reduce_turns = true)
    init!(st, ps)
    HybridPlasmaPIC._implicit_em_stage!(st, ps, T(10))
    w = st.work
    HybridPlasmaPIC._implicit_em_residual!(w.residual, st, w.z, false)
    @test w.endpoint.Jraw[1] == raw
    @test error(w.endpoint.J[1]) <= 32eps(T)
end

# One zero-weight marker sees a uniform field. The rounded Boris endpoint
# is always e, but for a negative opening velocity the true discrepancy
# from the initial Newton guess is e + eps(e)/2, just above tolerance.
function check_tied_rows(T, build, root)
    ps = [ParticleSet{3,T}(Int(root); q = 1, m = 1)]
    p = only(ps)
    fill!(p.weight, 0)
    foreach(a -> fill!(a, T(1 / 2)), p.x)
    st = build(ps; nonlinear_rtol = 0)
    e = 64eps(T)
    fill!(parent(st.fields.E[2]), e)
    for sign in (1, 0, -1)
        fill!(p.v[2], sign == -1 ? -eps(e) / 2 : sign * eps(e) / 4)
        init!(st, ps)
        if sign == -1
            @test_throws "final_domain" step!(st, ps, nextfloat(one(T)))
            @test st.step[] == 0 && st.last_report === nothing && !st.busy
            @test step!(st, ps, T(1 / 2)) === st
        else
            @test step!(st, ps, one(T)) === st
            @test st.last_report.velocity_residual == st.last_report.tolerance == e
        end
    end

    # A uniform current survives deposition, but its normalized Ampère
    # row underflows. A zero absolute tolerance cannot admit this row.
    q = T(2)^(T === Float32 ? -108 : -1000)
    field = T(2)^(T === Float32 ? 50 : 140)
    @test q > 0 && iszero(q / field)
    species = [ParticleSet{3,T}(root ? prod(ROW_CELLS) : 0; q = a, m = 1) for a in (q, -q)]
    for p in species
        for i in eachindex(p.weight), d = 1:3
            p.x[d][i] = CartesianIndices(ROW_CELLS)[i][d] - 1
        end
        fill!(p.weight, 1)
        fill!(p.v[3], 1)
    end
    fill!(species[1].v[2], 1)
    st = build(species; nonlinear_atol = 0)
    fill!(parent(st.fields.E[3]), field)
    init!(st, species)
    @test_throws "final_domain" step!(st, species, one(T))
    @test st.step[] == 0 && st.last_report === nothing && !st.busy
    @test all(==(q), st.work.endpoint.J[2])
    @test step!(st, species, zero(T)) === st
end

function row_plasma(T, mixed; empty = false)
    n = empty ? 0 : prod(ROW_CELLS)
    species = [ParticleSet{3,T}(n; q, m = 1) for q in (-1, 1)]
    for p = 1:n
        x = Tuple(CartesianIndices(ROW_CELLS)[p]) .- 0.5
        for ps in species
            ps.weight[p] = (mixed ? 13 : 12) * 64eps(T)
            for d = 1:3
                ps.x[d][p] = d == 3 ? x[d] / 2 : x[d]
            end
        end
        v = cospi(2sum(x) / 5)
        for d = 1:3
            species[1].v[d][p] = mixed && d > 1 ? -v : v
        end
    end
    return species
end

function check_maxwell_rows!(st, species, mixed, set_by!, global_max, snapshot)
    T = typeof(st.c)
    h = T(1 / 16)
    init!(st, species)
    f = st.fields
    if mixed
        # The raw rows pass at the opening guess but the projected E fails.
        before = snapshot()
        @test_throws "final_residual" step!(st, species, h)
        @test isempty(differences(snapshot(), before))
        h /= 2
    end
    step!(st, species, h)
    r = st.last_report
    @test r.newton_iterations == 0
    @test all(a -> all(iszero, parent(a)), f.B)
    # With zero opening fields and no Newton update, Ampère reduces to
    # h*J for the raw unknown and E + h*J for the published endpoint.
    raw = global_max(h * maximum(a -> maximum(abs, parent(a)), f.J))
    physical = global_max(maximum(1:3) do c
        maximum(abs, parent(f.E[c]) .+ h .* parent(f.J[c]))
    end)
    @test (physical > raw) == mixed
    @test r.electric_residual == max(raw, physical) <= r.tolerance
    @test r.delta_kinetic == 0 && r.current_work != 0
    @test r.energy_change == r.delta_field == sum(r.defects) > 0
    mixed || return

    # An admitted longitudinal By lies below the divergence gate. Only
    # the y = 0 plane exceeds the nonlinear tolerance when projection
    # removes it. Preserve the previous step's work and phase on failure.
    set_by!(f.B[2], T(9 / 8) * 64eps(T))
    @test implicit_em_diagnostics(st).magnetic_divergence <= 256eps(T)
    before = snapshot()
    @test_throws "final_residual" step!(st, species, h / 4)
    @test isempty(differences(snapshot(), before))
    @test step!(st, species, zero(T)) === st
    set_by!(f.B[2], 32eps(T))
    step!(st, species, h / 4)
    @test st.last_report.magnetic_residual ≈ 32eps(T)
end

# For h = 2^k + 9/8, both charges return to the same x at both evaluations.
# The y velocities have opposite signs on two distinct x planes. Each
# neutral pair carries a transverse current at y = 77/256 ± 9n/16 modulo n.
turn_exponent(T) = T === Float32 ? 16 : 46
turn_interval(T) = T(2)^turn_exponent(T) + T(9 / 8)
turn_weight(T) = ldexp(eps(T), -turn_exponent(T) - 6)
function turn_pairs(T, n; empty = false)
    ps = [ParticleSet{3,T}(empty ? 0 : 2; q, m = 1) for q in (-1, 1)]
    for p in ps, i in eachindex(p.id)
        p.id[i] = i
        p.weight[i] = turn_weight(T)
        p.x[1][i] = i - 1
        p.x[2][i] = 77 / 256
        p.v[1][i] = p.q * 16n
        p.v[2][i] = i == 1 ? n : -n
    end
    return ps
end
function turn_current(T, n, cell)
    i, j, k = cell
    (i < 2 && iszero(k)) || return zero(T)
    middle = 77 / 256 + (iszero(i) ? 1 : -1) * 9n / 16
    distance = abs(rem(j - middle, n, RoundNearest))
    return 32n * turn_weight(T) * T(max(0, 1 - distance))
end
function check_turn_positions(st, n, steps)
    for p in st.owners, i in eachindex(p.id)
        id = Int(p.id[i])
        y = mod(77 / 256 + (id == 1 ? 1 : -1) * steps * n / 8, n)
        @test map(x -> x[i], p.x) == (id - 1, y, 0)
    end
    # h*J is below the default tolerance. This isolates the ballistic
    # trajectories and the raw current from any Newton update.
    @test st.last_report.newton_iterations == 0
    @test st.last_report.energy_change == 0
    @test all(iszero, parent(st.fields.rho_np1))
end

# The x axis is undecomposed. The two transverse waves are in quadrature.
# For E=(0, cos(kx), 0), B=(0, sin(kx), 0), the exact inverse retains
# both y components divided by 1+t² and adds the two z components.
function check_vacuum_scales(T, build, root)
    hpic = HybridPlasmaPIC
    far = T(2)^(T == Float32 ? 28 : 57)
    huge = T(2)^(T == Float32 ? 64 : 512)
    tiny = T(2)^(T == Float32 ? -80 : -600)
    for (c, h, electric, magnetic, strength) in (
        (far, inv(far)^2, 1, 1, 1),
        (inv(far), 1, 1, 1, 1),
        (tiny, tiny, inv(tiny), 1, 1),
        (huge, inv(huge), 1, huge, inv(huge) / huge),
        (2, floatmax(T) / 2, 1, 1, 1),
    )
        st = build(ParticleSet{3,T}[]; c)
        w = st.work
        w.h, w.electric_scale, w.magnetic_scale = T(h), T(electric), T(magnetic)
        inverse = hpic._implicit_pic_right_preconditioner(st)
        n = length(parent(st.fields.rho_n))
        input, want = zeros(T, 6n), zeros(T, 6n)
        r = BigFloat(c) * magnetic / electric
        t = BigFloat(h) * c * st.g.kvec[1][2] / 2
        scale = inv(1 + t^2)
        for i = 1:n
            angle = 2mod(i - 1, 3) / 3
            u, v = T(cospi(angle)), T(sinpi(angle))
            input[i] = want[i] = u
            input[n+i] = u
            input[4n+i] = strength * v
            want[n+i] = scale * u
            want[4n+i] = scale * strength * v
            want[2n+i] = scale * t * r * strength * u
            want[5n+i] = scale * t / r * v
        end
        output = hpic.mul!(similar(input), inverse, input)
        @test maximum(abs, output - want) <= 64eps(T)
    end

    # c is normal, but h*c*k/2 may be subnormal or round to zero.
    # A transverse electric input of amplitude 1/h makes -h*curl(E)/2
    # order one in the magnetic equation, even for these small products.
    c = T(2)^(T == Float32 ? -120 : -990)
    for power in (T == Float32 ? (29, 40) : (84, 100))
        h = T(2)^(-power)
        st = build(ParticleSet{3,T}[]; c)
        st.work.h = h
        inverse = hpic._implicit_pic_right_preconditioner(st)
        n = length(parent(st.fields.rho_n))
        input, want = zeros(T, 6n), zeros(T, n)
        for i = 1:n
            angle = 2mod(i - 1, 3) / 3
            input[n+i] = T(cospi(angle)) / h
            want[i] = T(sinpi(angle)) * st.g.kvec[1][2] / 2
        end
        output = hpic.mul!(similar(input), inverse, input)
        @test maximum(abs, output[5n+1:end] - want) <= 64eps(T)

        # Swap h and c so the same small t now enters the electric row.
        st = build(ParticleSet{3,T}[]; c = h)
        st.work.h, st.work.magnetic_scale = c, inv(c)
        inverse = hpic._implicit_pic_right_preconditioner(st)
        for i = 1:n
            input[4n+i] = -input[n+i] / h
            input[n+i] = zero(T)
        end
        hpic.mul!(output, inverse, input)
        @test maximum(abs, output[2n+1:3n] - want) <= 64eps(T)
    end

    # On a three-node line [0, A, -A] is a pure sine. Its derivative
    # is k*A/sqrt(3) times [2, -1, -1]. The direct coefficient or a
    # product before multiplication by the scale ratio can underflow
    # even though the entire corresponding solution block is normal.
    for direct in (true, false), electric in (true, false)
        power = T == Float32 ? (80, 85, 70, 120) : (560, 550, 540, 1000)
        h = T(2)^(direct ? power[1] : -power[2])
        strength = direct ? h : T(2)^(-power[3])
        ratio = direct ? far : T(2)^power[4]
        st = build(ParticleSet{3,T}[]; c = 1)
        st.work.h = h
        st.work.electric_scale = electric ? ratio : one(T)
        st.work.magnetic_scale = electric ? one(T) : ratio
        inverse = hpic._implicit_pic_right_preconditioner(st)
        n = length(parent(st.fields.rho_n))
        input = zeros(T, 6n)
        t = BigFloat(h) * st.g.kvec[1][2] / 2
        scale = BigFloat(strength) / (1 + t^2)
        cross = (electric ? -1 : 1) * scale * t * ratio / sqrt(big(3))
        source = electric ? n : 4n
        target = direct ? source : (electric ? 5n : 2n)
        want = zeros(T, n)
        for i = 1:n
            k = mod1(i, 3)
            input[source+i] = strength * (0, 1, -1)[k]
            want[i] = direct ? scale * (0, 1, -1)[k] : cross * (2, -1, -1)[k]
        end
        output = hpic.mul!(similar(input), inverse, input)
        @test maximum(abs, want) >= floatmin(T)
        @test maximum(abs, output[target+1:target+n] - want) <= 64eps(T) * maximum(abs, want)
    end

    # With zero weight the tracer cannot source either field. The rotation
    # is a unit Boris step for every c, even when c*maxabs(B) overflows.
    p = ParticleSet{3,T}(Int(root); q = 1, m = 1)
    fill!(p.weight, zero(T))
    foreach(x -> fill!(x, T(1 / 2)), p.x)
    fill!(p.v[1], one(T))
    st = build([p]; c = huge, nonlinear_rtol = 0, nonlinear_atol = 64eps(T))
    fill!(parent(st.fields.B[3]), huge)
    init!(st, st.owners)
    @test step!(st, st.owners, inv(huge)) === st
    @test implicit_em_diagnostics(st).last_report.current_work == 0
    if root
        @test [only(v) for v in p.v] ≈ T[0.6, -0.8, 0] atol = 256eps(T)
    end
end
