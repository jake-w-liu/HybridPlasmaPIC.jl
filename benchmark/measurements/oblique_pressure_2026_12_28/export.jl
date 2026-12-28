using Statistics, Test
using LinearAlgebra
include(joinpath(pwd(), "validation/42_preisser2020_oblique_shock/shock.jl"))
const _OBLIQUE_RUNS =
    (base = _OBLIQUE_BASE, mesh = (; _OBLIQUE_BASE..., cell = 0.25, protons = 20, helium = 5))
const HP = HybridPlasmaPIC
const m0 = HybridModel(PolytropicElectrons(0.0, 1.0, 5 / 3))
println((VERSION, Threads.nthreads(), BLAS.get_num_threads()))
function inspect_model(setting, seed)
    st, species = _oblique_shock_model(setting, seed)
    op, n, B, ui = st.op, st.fields.n, st.fields.B, st.fields.ui
    rms(v) = sqrt(mean(abs2, view(v, 5:size(v, 1)-4, :)))
    full(a) = sqrt(sum(v -> rms(v)^2, a))
    alloc() = ntuple(i -> zero(n), 3)
    w = st.work.hall
    hot, cold, ehat, gradient = ntuple(i -> alloc(), 4)
    mixed_hall_rhs!(hot, B, n, ui, st.model, op, w)
    mixed_hall_rhs!(cold, B, n, ui, m0, op, w)
    actual = map(-, hot, cold)
    @test all(iszero, actual[1]) && all(iszero, actual[2])
    grad = @. (5 / 8.0) * (n^(2 / 3) - 1.0)
    mixed_gradient!((ehat[1], ehat[2]), grad, op)
    mixed_curl!(gradient, ehat, op)
    @test rms(gradient[3]) < 1e-12
    # Compare the source in production space with an unambiguous manufactured control.
    projected = alloc()
    zero_vector = alloc()
    mixed_hall_rhs!(cold, B, n, zero_vector, st.model, op, w)
    HP._open_hall_project_rate!(st, projected, cold, B)
    @test full(map(-, cold, actual)) < 1e-12
    hz = op.dx[1]
    nx, ny = op.n
    open(joinpath(only(ARGS), "init$(hz)_$(setting.protons)_$(seed).bin"), "w") do io
        write(io, n, actual[3], hot[1], hot[2], hot[3], projected[3], gradient[3])
    end
end
mkdir(only(ARGS))
@testset "Projection samples" begin
    for seed = 1:4, setting in (_OBLIQUE_RUNS.base, _OBLIQUE_RUNS.mesh), protons in (64, 20)
        inspect_model((; setting..., protons, helium = protons ÷ 4), seed)
        GC.gc(true)
    end
end
