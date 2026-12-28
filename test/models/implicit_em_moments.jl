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
