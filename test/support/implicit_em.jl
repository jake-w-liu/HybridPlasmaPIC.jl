# A neutral pair at each cell center. The Fourier wave has k proportional
# to (1, 1, 2), so projection changes the largest component of the residual.
const ROW_CELLS = (5, 5, 5)
const ROW_LENGTHS = (5, 5, 2.5)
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
