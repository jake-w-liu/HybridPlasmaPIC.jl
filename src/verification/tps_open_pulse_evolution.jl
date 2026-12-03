function _spatial_rows(n, dt, ds, comps; offset = 0, count = n)
    return [((j - 1) * n + i + offset - 1) * dt + k for k = 1:ds, i = 1:count, j in comps][:]
end
function _stencil(mesh, d)
    st = Tuple{UnitRange{Int},UnitRange{Int},Matrix{ComplexF64}}[]
    rows(c, a) = ((a-1)*mesh.nt+c-1)*d+1:((a-1)*mesh.nt+c)*d
    _maxwell_blocks(mesh, d) do i, j, a, b, A
        push!(st, (rows(i, a), rows(j, b), A))
    end
    return st
end
function _maxwell!(out, st, field)
    fill!(out, 0)
    for (i, j, a) in st
        mul!(view(out, i), a, view(field, j), 1, 1)
    end
    return out
end
function _fact(s, P, st, ko, kc, er, fr, ce)
    n = length(P.l)
    idx = zeros(Int, 2n)
    sg = ones(2n)
    for i = 1:n
        idx[P.l[i]] = i
        idx[P.r[i]] = i
        sg[P.r[i]] = P.v[i]
    end
    a = Matrix{ComplexF64}(s * I, n, n)
    function deposit!(rows, cols, A, sign)
        for (j, jj) in enumerate(cols)
            jjr = idx[jj]
            z = sign * sg[jj] / 2
            @inbounds for (i, ii) in enumerate(rows)
                a[idx[ii], jjr] += z * sg[ii] * A[i, j]
            end
        end
    end
    for (i, j, b) in st
        deposit!(i, j, b, -1)
    end
    deposit!(er, fr, ko, 1)
    deposit!(ce, ce, kc, 1)
    return lu!(a)
end

"""Initialize a deterministic magnetic pulse in both sectors (`parity=0`) or one
sector. Defaults correspond to the manuscript's enriched pulse grid; resolution
keywords permit explicitly labelled cost/accuracy controls. No result files are read."""
function pulse_model(;
    n::Int = 24,
    degree::Int = 5,
    maxwell_degree::Int = 7,
    orbit_degree::Int = 5,
    energy_order::Int = 10,
    energy_panel_width = 5.0,
    orbit_subcells::Int = 2,
    geometry_order::Int = 32,
    exterior_nx::Int = 24,
    cold_nx::Int = 32,
    perpendicular_degree::Int = 2,
    phase_subdivisions::Int = 4,
    energetic::Bool = true,
    parity::Int = 0,
    dt::Real = 0.5,
    lead = 60.0,
    buffer = 24.0,
    ramp = 32.0,
    damping = 0.5,
)
    dt = Float64(dt)::Float64
    s = 2 / dt
    maxwell_degree >= degree >= 0 &&
        0 < phase_subdivisions &&
        isfinite(s) &&
        s > 0 &&
        parity in (-1, 0, 1) || throw(ArgumentError("invalid field, time or phase configuration"))
    mesh = lead_mesh(n; lead, buffer, ramp, damping)
    src = pulse_source(energetic)
    d = maxwell_degree + 1
    dk = degree + 1
    srcg = K.orbit_model(;
        n,
        degree,
        orbit_degree,
        energy_order,
        energy_panel_width,
        orbit_subcells,
        geometry_order,
        exterior_nx,
        perpendicular_degree,
        source = src,
    )
    g = _extended(srcg, mesh, orbit_subcells, geometry_order)
    c = K.cold_core(; n, degree, nx = cold_nx, perpendicular_degree, source = src)
    st = _stencil(mesh, d)
    sectors = [_sector(mesh.nt, d, p) for p in (parity == 0 ? (-1, 1) : (parity,))]
    ksize = g.n * g.ds
    ko = zeros(ComplexF64, 3ksize, 5ksize)
    os = OrbitMemory[]
    K._each_orbit(g, :all) do o, f, df
        K._accumulate_matrix!(ko, g, o, s, f, df; cell_damping = mesh.sigma)
        push!(os, _orbit_memory(g, o, f, df, s, mesh.sigma, phase_subdivisions))
    end
    kc = K.cold_action(c, s, Matrix{ComplexF64}(I, 3n * dk, 3n * dk))
    er = _spatial_rows(mesh.nt, d, dk, 1:3)
    fr = _spatial_rows(mesh.nt, d, dk, (1, 2, 3, 5, 6))
    ce = _spatial_rows(mesh.nt, d, dk, 1:3; offset = mesh.extra, count = n)
    fac = [_fact(s, P, st, ko, kc, er, fr, ce) for P in sectors]
    z = zeros(ComplexF64, dk, mesh.nt, 3)
    a = _cold_memory(c, s)
    inner = _spatial_rows(mesh.nt, d, d, 1:6; offset = mesh.extra, count = n)
    return (;
        mesh,
        dt,
        s,
        parity,
        energetic,
        src,
        d,
        dk,
        D = Val(orbit_degree + 1),
        sectors,
        st,
        os,
        a,
        fac,
        er,
        inner,
        field = initial_field(mesh, d; parity),
        J = z,
        rho = zeros(ComplexF64, dk, mesh.nt),
        step = Ref(0),
    )
end

"""Advance stored fields, trapped/passing phase coefficients, and the cold Hermite
state by one projected implicit midpoint step. If audited, return an independent
six-equation Maxwell residual, field work/loss balance and source charge data."""
step!(m; audit = false) = _step!(m, m.D, audit)
function _step!(m, D, audit)
    h = m.mesh
    s = m.s
    J = zero(m.J)
    for o in m.os
        _history!(o, D)
        _observe!(J, nothing, o, o.history, false, D)
    end
    _cold_history!(m.a)
    _cold_current!(J, nothing, m.a, m.a.history, h.extra)
    rhs = s .* m.field
    rhs[m.er] .-= s .* vec(J)
    mid = zero(rhs)
    for (P, lu) in zip(m.sectors, m.fac)
        left = lu \ ((rhs[P.l] + P.v .* rhs[P.r]) ./ 2)
        mid[P.l] .+= left
        mid[P.r] .+= P.v .* left
    end
    F = reshape(mid, m.d, h.nt, 6)
    oldJ, oldrho = audit ? _physical_moments(m, D) : (nothing, nothing)
    for o in m.os
        _orbit_advance!(o, F, s, D)
    end
    _cold_advance!(m.a, F, s, h.extra)
    old = copy(m.field)
    m.field .= 2 .* mid .- old
    m.step[] += 1
    audit || return nothing
    newJ, newrho = _physical_moments(m, D)
    physical = (oldJ + newJ) ./ 2
    rate = (m.field - old) ./ m.dt
    maxwell = _maxwell!(similar(mid), m.st, mid)
    residual = rate - maxwell
    residual[m.er] .+= vec(physical)
    work = real(dot(mid[m.er], vec(physical))) / 2
    loss = -real(dot(mid, maxwell)) / 2
    change = (sum(abs2, m.field) - sum(abs2, old)) / (4m.dt)
    defects = (;
        maxwell_relative = norm(residual) / max(norm(rate), floatmin()),
        work,
        loss,
        change,
        energy_relative = abs(change + work + loss) /
                          max(abs(change) + abs(work) + abs(loss), floatmin()),
    )
    return (; defects, oldrho, newrho, physical)
end
function _physical_moments(m, D)
    J = zero(m.J)
    rho = zero(m.rho)
    for o in m.os
        _observe!(J, rho, o, o.state, true, D)
    end
    _cold_current!(J, rho, m.a, m.a.state, m.mesh.extra)
    return J, rho
end
