# Hall-MHD: fluid ions and massless electrons on a periodic grid.
using HybridPlasmaPIC, LinearAlgebra, Serialization, Test, Main.TestSupport
# The code of this file runs too rarely to be worth optimizing.
Base.Experimental.@compiler_options optimize = 0 compile = min infer = false

# The wave vector k and two directions that complete it to a right-handed system. The line
# has electrons of scalar pressure and the plane has the tensor pressure of CGL electrons.
frame(n, L, k, e1) = (; n, L, k, e1, e2 = normalize(k) × e1)
const LINE = frame((7,), (Float64(pi),), [2.0, 0, 0], [0, 1, 0])
const PLANE = frame((7, 7), (2pi / 3, pi / 2), [3.0, 4, 0], [0, 0, 1])
const THERMAL, GYROTROPIC = IsothermalElectrons(0.2), CGLElectrons(0.1, 0.3, 1, 1)

# The phase k*x of each node in units of pi.
phases(grid) = [2 * sum(Tuple(I) .- 1) / 7 for I in CartesianIndices(grid.n)]

# The vector field along*k/|k| + real(a)*e1 + imag(a)*e2 with a = amplitude*exp(i*k*x).
function transverse(grid, along, amplitude)
    a = amplitude .* cispi.(phases(grid))
    parallel = along .* normalize(grid.k)
    return ntuple(c -> parallel[c] .+ real.(a) .* grid.e1[c] .+ imag.(a) .* grid.e2[c], 3)
end

const FLOW, GUIDE = 0.7, 1.5

function wave(grid, closure, u, b; flow = FLOW, density = 2.0, options...)
    st = HallMHDState(FourierGrid(grid.n, grid.L), HallMHDModel(closure; options...))
    fill!(st.fields.n, density)
    foreach(copyto!, st.fields.ui, transverse(grid, flow, u))
    foreach(copyto!, st.fields.B, transverse(grid, GUIDE, b))
    return st
end

close_to(fields, expected; atol = 1024eps()) = all(isapprox.(fields, expected; atol))

# For a circular wave, curl(a) = -|k|*a and k x a = i*|k|*a. The density n, |B| and the pressures
# stay uniform at any amplitude, so the equations reduce to those of the amplitudes u and b
# with the uniform parts U and B0 along k:
#
#     E = i*(B0*u - U*b) + |k|*(i*B0*s/n - eta - etaH*k^2)*b,
#     du/dt = i*|k|*(B0*s*b/n - U*u),    db/dt = |k|*E.
#
# The tension s is 1 - (p_par - p_perp)/B^2, and the pressures of these CGL electrons are
# p_perp = 0.1*n*|B| and p_par = 0.3*n^3/B^2.
@testset "A circular wave of any amplitude follows the equations of its amplitudes" begin
    eta, etaH, h, n = 0.02, 0.003, 1 / 32, 2.0
    for (grid, closure) in ((LINE, THERMAL), (PLANE, GYROTROPIC))
        k = norm(grid.k)
        function tension(b)
            closure === THERMAL && return 1.0
            B = hypot(GUIDE, abs(b))
            return 1 - (0.3 * n^3 / B^2 - 0.1 * n * B) / B^2
        end
        electric(u, b) =
            im * (GUIDE * u - FLOW * b) + k * (im * GUIDE * tension(b) / n - eta - etaH * k^2) * b
        rates((u, b)) = [im * k * (GUIDE * tension(b) * b / n - FLOW * u), k * electric(u, b)]
        start = [0.3 - 0.2im, 0.4 + 0.1im]
        st = wave(grid, closure, start...; Ti = 0.1, η = eta, ηH = etaH)
        step_hall_mhd!(st, h)
        first = rates(start)
        second = rates(start + h / 2 * first)
        third = rates(start + h / 2 * second)
        fourth = rates(start + h * third)
        u, b = start + h / 6 * (first + 2second + 2third + fourth)
        @test (st.time[], st.step[]) == (h, 1)
        fields = st.fields
        @test fields.n ≈ fill(n, grid.n) rtol = 64eps()
        @test close_to(fields.ui, transverse(grid, FLOW, u))
        @test close_to(fields.B, transverse(grid, GUIDE, b))
        # The derivative of B multiplies its rounding errors by up to 15 on the plane.
        @test close_to(fields.J, transverse(grid, 0, -k * b); atol = 4096eps())
        E, expected = map(copy, fields.E), transverse(grid, -imag(conj(u) * b), electric(u, b))
        @test close_to(E, expected; atol = 4096eps())
        # Ohm's law alone gives the same field.
        foreach(a -> fill!(a, 0), fields.E)
        @test hall_mhd_ohms_law!(st) === st && fields.E == E
    end
end

# With the phase p = k*x, the density n = 1 + a*cos(p), the velocity A*sin(p) and a uniform
# field B there is no current. The electron force is F = -a*sin(p)*G(n) with G = Te*k for
# isothermal electrons. For p_perp = 0 and p_par = c*n^3/B^2 it is G = 3c*n^2*(B.k)*B/B^4, and
# curl(F/n) then has the harmonics 1 and 2 only. In one dimension the curl of F/n is zero.
@testset "The rates of a compressible flow have their closed form" begin
    a, c, Te, Ti = 0.25, 0.3, 0.2, 0.1
    A, B = [0.3, -0.2, 0.4], [0.6, 1.2, -0.4]
    # On the line, the floor replaces the density where it is below one.
    for (grid, closure, nfloor) in ((LINE, THERMAL, 1), (PLANE, CGLElectrons(0, c, 1, 1), 1e-6))
        st = HallMHDState(FourierGrid(grid.n, grid.L), HallMHDModel(closure; Ti, nfloor))
        k, S, C = grid.k, sinpi.(phases(grid)), cospi.(phases(grid))
        n = 1 .+ a .* C
        st.fields.n .= n
        for d = 1:3
            st.fields.ui[d] .= A[d] .* S
            st.fields.B[d] .= B[d]
        end
        rates = hall_mhd_rhs!(st)
        slope = C .+ a .* (C .^ 2 .- S .^ 2) # The derivative of n*sin(p).
        @test close_to((rates.dn,), (-(k ⋅ A) .* slope,))
        stress = closure === THERMAL ? 0 : 3c * (B ⋅ k) / (B ⋅ B)^2
        force(d) = Ti * k[d] .+ (closure === THERMAL ? Te * k[d] : stress * B[d] .* n .^ 2)
        push(d) = a .* S .* force(d) ./ max.(n, nfloor)
        @test close_to(rates.du, ntuple(d -> push(d) .- (k ⋅ A) * A[d] .* S .* C, 3))
        induction = (B ⋅ k) .* A .- (k ⋅ A) .* B
        bend = -a * stress .* (k × B)
        @test close_to(rates.dB, ntuple(d -> induction[d] .* C .+ bend[d] .* slope, 3))
    end
end

@testset "Only the projection removes the divergence of the field" begin
    # A field along its own wave vector has no curl and no force.
    for (options, kept) in ((; project_b = false) => 1, (;) => 0)
        st = wave(LINE, THERMAL, 0, 0; flow = 0)
        st.fields.B[1] .= cospi.(phases(LINE))
        step_hall_mhd!(st, 1 / 8; options...)
        @test close_to(st.fields.B, (kept .* cospi.(phases(LINE)), zeros(7), zeros(7)))
    end
end

@testset "A step that fails leaves the state unchanged" begin
    still(b; options...) = wave(LINE, THERMAL, 0, b; flow = 0, options...)
    # A density at the floor is accepted.
    @test step_hall_mhd!(still(0; nfloor = 2), 1 / 8).step[] == 1
    # In the next three cases each rate is about 2^1022, and the weighted sum of the four rates
    # overflows. The rates are -k*n*u, u*du/dx and -eta*k^2*b.
    dense, fast = still(0; density = 2.0^1000), still(0; density = 1.0)
    dense.fields.ui[1] .= 2.0^21 .* sinpi.(phases(LINE))
    fast.fields.ui[1] .= 2.0^511 .* sinpi.(phases(LINE))
    strong = still(2.0^20; η = 2.0^1000)
    # The last field decays with eta*k^2*h = 32. RK4 multiplies it by -15, 241, -7711 in its
    # stages and by 38710 at the end, where eta*J = 8e303*38710 is the first overflow.
    stiff = still(1; η = 4e303)
    for (message, st, h) in (
        ("density fell below nfloor", still(0; nfloor = nextfloat(2.0)), 1 / 8),
        ("density went non-finite", dense, 2.0^-1000),
        ("velocity component 1 went non-finite", fast, 2.0^-600),
        ("magnetic component 2 went non-finite", strong, 2.0^-1010),
        ("electric field went non-finite", stiff, 2e-303),
        ("requires nonnegative dt", still(1), -1 / 8),
        ("requires finite dt", still(1), NaN),
        ("requires dt = 0 or", still(1), floatmin()),
    )
        check_rejected(() -> step_hall_mhd!(st, h), message, st)
    end
    st = still(1)
    before = saved_state(st)
    @test step_hall_mhd!(st, 0) === st && isempty(differences(saved_state(st), before))
end

# An archive of this model can be read but not loaded, so `check_restart` does not apply.
@testset "A restart repeats the next step and an archive holds the same state" begin
    original = wave(LINE, THERMAL, 0.3, 0.4im; Ti = 0.1, η = 0.02, ηH = 0.003)
    step_hall_mhd!(original, 1 / 32)
    restored = HallMHDState(FourierGrid(LINE.n, LINE.L), HallMHDModel(THERMAL))
    mktempdir() do directory
        raw, archive = joinpath(directory, "raw"), joinpath(directory, "archive")
        save_checkpoint(raw, original)
        archive_run(archive, original; rng_seed = 1)
        state = deserialize(raw)
        @test isequal(load_archive(archive).state, state)
        @test load_checkpoint!(restored, raw) === restored
        @test isempty(differences(saved_state(restored), saved_state(original)))
        foreach(st -> step_hall_mhd!(st, 1 / 16), (original, restored))
        @test isempty(differences(saved_state(restored), saved_state(original)))
        for (message, change) in (
            "integrator rk4" => (; integrator = :rk4),
            "model type" => (; model = HallMHDModel(IsothermalElectrons(1.0f0))),
            "Ti must be finite" => (; model = HallMHDModel(THERMAL, -1.0, 0.0, 0.0, 1.0)),
            "time must be finite" => (; time = NaN),
            "floor_count must be" => (; floor_count = 8),
            "valid checkpoint container" => (; fields = nothing),
            "has 2 stage_lapJ arrays" => (; stage_lapJ = state.stage_lapJ[1:2]),
        )
            serialize(raw, merge(state, change))
            check_rejected(() -> load_checkpoint!(original, raw), message, original)
        end
    end
end

@testset "Invalid models are rejected" begin
    grid, evolving = FourierGrid(LINE.n, LINE.L), EvolvingElectrons(5 / 3)
    unchecked = HallMHDModel(evolving, 0.0, 0.0, 0.0, 1.0)
    check_inputs(
        "Ti must be finite and non-negative" => () -> HallMHDModel(THERMAL; Ti = -1),
        "η must be finite and non-negative" => () -> HallMHDModel(THERMAL; η = -1),
        "ηH must be finite and non-negative" => () -> HallMHDModel(THERMAL; ηH = -1),
        "nfloor must be finite and positive" => () -> HallMHDModel(THERMAL; nfloor = 0),
        "HallMHDModel does not evolve" => () -> HallMHDModel(evolving),
        "HallMHDState does not evolve" => () -> HallMHDState(grid, unchecked),
    )
end
