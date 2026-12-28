using HybridPlasmaPIC, Test, Main.TestSupport

function paired_mode(model)
    species = [ParticleSet{1,Float64}(5; q, m = 1) for q in (-1, 1)]
    for ps in species
        ps.x[1] .= 0:4
        ps.weight .= 1
    end
    st = if model === :spectral
        ImplicitEMPICStepper(FourierGrid((5,), (5.0,)), CIC(), species)
    else
        grid = YeeGrid((5,), (5.0,); boundaries = (:periodic,))
        ImplicitYeeEMPICStepper(grid, species; shape = YeeTriangularCloud(0.5), kinematics = model)
    end
    fill!(st.fields.E[2], 1)
    return init!(st, species), species
end

function replaced(x; changes...)
    T = typeof(x)
    return T(map(name -> get(changes, name, getfield(x, name)), fieldnames(T))...)
end

@testset "The closing field must account for the reported gain in $model" for model in (
    :spectral,
    :nonrelativistic,
    :relativistic,
)
    function cold_current()
        st, species = paired_mode(model)
        fill!(st.fields.E[2], 0)
        foreach(ps -> fill!(ps.v[2], ps.q), species)
        return init!(st, species), species
    end
    advance!(st, species) = step!(st, species, 1 / 4)
    # The neutral counterstreams create a transverse field from zero.
    # Removing it requires negative opening energy. Inflating it requires
    # more energy than all opening components at both scale limits.
    message = "opening field energy"
    refused = Pair[message => s -> (fill!(s.fields.E[2], value); s) for value in (0, 128)]
    work = "current differs from the reported grid work"
    # Reversing the transverse current preserves its norm and continuity.
    # At zero opening energy its projection on the closing field fixes the sign.
    function reverse_current(s)
        current = model === :spectral ? s.fields.J : s.current
        current[2] .*= -1
        return s
    end
    push!(refused, work => reverse_current)
    model === :spectral && push!(refused, work => s -> (fill!(s.fields.Jraw[2], 0); s))
    check_restart(cold_current, advance!; refused)
    st, species = cold_current()
    advance!(st, species)
    r = model === :relativistic ? st.last_report.solve : st.last_report
    @test r.delta_field > 0
    original = copy(st.fields.E[2])
    fill!(st.fields.E[2], 0)
    diagnose = model === :spectral ? implicit_em_diagnostics : implicit_yee_em_diagnostics
    @test_throws message diagnose(st)
    @test_throws message step!(st, species, 0)
    @test_throws message advance!(st, species)
    @test st.step[] == 1 && st.time[] == 1 / 4
    copyto!(st.fields.E[2], original)
    current = model === :spectral ? st.fields.J : st.J
    original_j = copy(current[2])
    fill!(current[2], 0)
    @test_throws work diagnose(st)
    @test_throws work step!(st, species, 0)
    @test_throws work advance!(st, species)
    copyto!(current[2], original_j)
    @test advance!(st, species) === st
end

@testset "An opening momentum must fit the available energy, $model" for model in (
    :spectral,
    :nonrelativistic,
    :relativistic,
)
    # A spatially uniform pulse accelerates a neutral pair from rest.
    # The final kinetic energy all came from work during this interval.
    proper = model === :relativistic
    message = "opening kinetic energy and momentum"
    function change_momentum(r)
        p = (big(0) // 1, big(-1) // 8, big(0) // 1)
        changed = replaced(proper ? r.solve : r; momentum_change = p)
        return proper ? replaced(r; solve = changed) : changed
    end
    function at_rest(s)
        foreach(ps -> fill!(ps.v[2], 0), s.species)
        return s
    end
    refused = [
        message => s -> merge(s, (; last_report = change_momentum(s.last_report))),
        (proper ? "saved proper momenta differ" : message) => at_rest,
    ]
    advance!(st, species) = step!(st, species, 1 / 4)
    check_restart(() -> paired_mode(model), advance!; refused)
    st, species = paired_mode(model)
    advance!(st, species)
    original = st.last_report
    @test (proper ? original.solve : original).delta_kinetic > 0
    st.last_report = change_momentum(original)
    diagnose = model === :spectral ? implicit_em_diagnostics : implicit_yee_em_diagnostics
    @test_throws message diagnose(st)
    @test_throws message step!(st, species, 0)
    @test_throws message advance!(st, species)
    @test st.step[] == 1 && st.time[] == 1 / 4
    st.last_report = original
    @test advance!(st, species) === st
end
