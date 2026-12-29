using HybridPlasmaPIC, Test, LinearAlgebra
using Serialization: serialize
import CUDA

CUDA.functional() && CUDA.cuFFT.functional() ||
    error("The resident models require an NVIDIA GPU and cuFFT")
CUDA.allowscalar(false)
device(a::Vector{T}) where {T} = CUDA.CuArray{T,1,CUDA.DeviceMemory}(a)
function line(x; speed = 0.0, transverse = 0.0, q = 1.0, weight = 1.0)
    p = ParticleSet{1,Float64}(length(x); q, m = 1)
    p.x[1] .= x
    p.v[1] .= speed
    p.v[2] .= transverse
    p.v[3] .= 0.0
    p.weight .= weight
    return ParticleSet{1,Float64}(
        map(device, p.x),
        map(device, p.v),
        device(p.weight),
        device(p.id),
        device(p.tag),
        p.q,
        p.m,
    )
end

function check_fixed_clock(st, snapshot, diagnose)
    before = snapshot(st)
    changed = nextfloat(before.time)
    st.time = changed
    @test_throws "fixed step history" step!(st; dt = 0)
    @test_throws "fixed step history" step!(st)
    @test_throws "fixed step history" diagnose(st)
    @test (st.time, st.step) == (changed, before.step)
    st.time = before.time
    @test isequal(snapshot(st), before)
end

function replay(st, build, snapshot; edit! = nothing)
    mktempdir() do dir
        a = snapshot(st)
        path = joinpath(dir, "raw")
        save_checkpoint(path, st)
        target = build()
        load_checkpoint!(target, path)
        @test isequal(snapshot(target), a)
        if !isnothing(edit!)
            bad = deepcopy(a)
            edit!(bad)
            serialize(path, bad)
            @test_throws ArgumentError load_checkpoint!(target, path)
            @test isequal(snapshot(target), a)
        end
        archive = joinpath(dir, "archive")
        archive_run(archive, st; rng_seed = 3)
        other = build()
        load_archive!(other, archive)
        @test isequal(snapshot(other), a)
        return other
    end
end

@testset "Implicit electrostatic midpoint evolution and seam crossing" begin
    # A periodic lattice translates rigidly in the uniform mode.
    # v' = -E and E' = v, with midpoint tangent dt/2.
    function build(max_iterations = 48)
        ps = line((0:7) .+ 0.98; speed = 0.25, q = -1)
        init!(
            cuda_implicit_electrostatic_stepper(
                8,
                8.0,
                [ps];
                dt = 0.25,
                background_charge = 1,
                mean_electric = 0.125,
                max_iterations,
            ),
        )
    end
    st = build()
    snap = cuda_implicit_electrostatic_host_snapshot
    v, E = 0.25, 0.125
    x = (0:7) .+ 0.98
    t = 0.125
    for i = 1:4
        old = v
        v, E = ((1 - t^2) * v - 2t * E) / (1 + t^2), ((1 - t^2) * E + 2t * v) / (1 + t^2)
        x = mod.(x .+ t * (old + v), 8)
        step!(st)
        a = snap(st)
        @test only(a.species[1].x) ≈ x atol = 2e-10
        @test a.species[1].v[1] ≈ fill(v, 8) atol = 2e-10
        @test a.fields.Ex ≈ fill(E, 8) atol = 2e-10
        @test a.impulse ≈ fill(-t * (old + v), 8) atol = 2e-10
        @test maximum(abs, a.fields.rho) < 2e-10
        r = cuda_implicit_electrostatic_host_diagnostics(st).latest
        @test abs(r.work.energy_defect) < 2e-10
        @test r.iterations > 1
    end
    check_fixed_clock(st, snap, cuda_implicit_electrostatic_host_diagnostics)
    other = replay(st, build, snap; edit! = s -> s.impulse[2] += 0.25)
    step!(other)
    step!(st)
    @test isequal(snap(st), snap(other))
    limited = build(1)
    before = snap(limited)
    @test_throws ArgumentError step!(limited)
    @test isequal(snap(limited), before)
end

@testset "Implicit electrostatic face quadrature across TSC chart boundaries" begin
    ps = [
        line([0.48, 7.98]; speed = 0.5, weight = 0.25),
        line([1.53, 0.02]; speed = -0.5, weight = 0.25, q = -1),
    ]
    h = 0.125
    st = init!(cuda_implicit_electrostatic_stepper(8, 8.0, ps; dt = h))
    snap = cuda_implicit_electrostatic_host_snapshot
    a = snap(st)
    step!(st)
    b = snap(st)
    @test b.species[1].x[1][1] > 0.5
    @test b.species[1].x[1][2] < 0.1
    @test b.species[2].x[1][1] < 1.5
    @test b.species[2].x[1][2] > 7.9
    # Integrate each linear face basis by the trapezoid rule on either
    # side of its knot. Use the actual lifted endpoints for both species.
    faces(x) = max.(0, 1 .- abs.(mod.((0.5:1:7.5) .- x .+ 4, 8) .- 4))
    E = (a.fields.Ex .+ b.fields.Ex) ./ 2
    impulse = zeros(8)
    for (p, r) in zip(a.species, b.species), j = 1:2
        x = p.x[1][j]
        δ = mod(r.x[1][j] - x + 4, 8) - 4
        @test δ ≈ h / 2 * (p.v[1][j] + r.v[1][j]) atol = 2e-14
        y = x + δ
        knot = j == 1 ? (p.q > 0 ? 0.5 : 1.5) : x
        F = ((knot - x) * (faces(x) + faces(knot)) + (y - knot) * (faces(knot) + faces(y))) / (2δ)
        @test r.v[1][j] - p.v[1][j] ≈ h * p.q * dot(F, E) atol = 2e-11
        impulse .+= p.q * p.weight[j] * δ .* F
    end
    @test b.impulse ≈ impulse atol = 1e-14
    @test b.fields.Ex - a.fields.Ex ≈ -impulse atol = 2e-11
    @test b.fields.rho - a.fields.rho ≈ circshift(impulse, 1) - impulse atol = 1e-14
end

@testset "CGL tensor divergence in a helical magnetic field" begin
    n = 8
    k = 2π / n
    phase = k .* (0:(n-1))
    function build()
        B = map(device, (ones(n), cos.(phase), sin.(phase)))
        ions = [line(0.5:1:7.5; speed = 0.25)]
        closure = CGLElectrons(0.25, 0.5, 1.0, 1.0)
        init!(
            cuda_hybrid_stepper(
                (n,),
                (8.0,),
                HybridModel(closure; nfloor = 1e-8),
                ions;
                dt = 1e-4,
                NB = 2,
                B,
            ),
        )
    end
    st = build()
    snap = cuda_hybrid_host_snapshot
    a = snap(st)
    p = sqrt(2.0) / 4
    d = 0.25 - p
    deriv = (zeros(n), -k * d / 2 .* sin.(phase), k * d / 2 .* cos.(phase))
    for i = 1:3
        @test a.gyrotropic.fields.divergence[i] ≈ deriv[i] atol = 1e-13
    end
    step!(st)
    b = snap(st)
    g = b.gyrotropic.fields
    @test b.fields.pe ≈ 0.25 .* b.fields.n .* g.magnitude atol = 1e-13
    @test g.parallel ≈ 0.5 .* b.fields.n .^ 3 ./ g.magnitude .^ 2 atol = 1e-13
    replay(st, build, snap; edit! = s -> s.gyrotropic.fields.stress[2][3] += 0.125)
end

@testset "CAM-CL cyclic pair and frozen ion current" begin
    function build()
        B = map(device, (ones(8), zeros(8), zeros(8)))
        ions = [line(0.5:1:7.5; speed = 0.25)]
        model = HybridModel(IsothermalElectrons(0.125); nfloor = 1e-8)
        init_camcl!(cuda_camcl_stepper((8,), (8.0,), model, ions; dt = 1 / 32, NB = 4, B))
    end
    st = build()
    snap = cuda_camcl_host_snapshot
    step_camcl!(st)
    step_camcl!(st, 1 / 64; NB = 2)
    a = snap(st)
    r = cuda_camcl_host_diagnostics(st)
    @test r.velocity_offset == -1 / 128
    @test r.midpoint.charge_exact == 8
    @test r.midpoint.ion_current_exact == (2, 0, 0)
    @test a.pair.lead == a.pair.lag == a.pair.output == (ones(8), zeros(8), zeros(8))
    @test only(a.core.species[1].x) == (0.5:1:7.5) .+ 3 / 256
    replay(st, build, snap)
end

@testset "Axial Hall absorption and cold emission at the closing time" begin
    function build(limit = 2)
        ps = line([collect(0.5:1:7.5); 8 - 1 / 16]; speed = 0.5)
        inlet = OpenHallReservoir(1.0, 0.5, 0.0; weight = 1 / 32, tag = UInt32(9))
        sources = [((source = inlet, stock = 3), nothing)]
        model = HybridModel(IsothermalElectrons(0.0); nfloor = 1e-8)
        init!(
            cuda_axial_open_hall(
                9,
                8.0,
                model,
                [ps];
                dt = 1 / 8,
                subcycles = 2,
                guide_field = 0.25,
                ion_boundary = (:specular, :absorbing),
                sources,
                max_births = limit,
            ),
        )
    end
    st = build()
    snap = cuda_axial_open_hall_host_snapshot
    step!(st)
    a = snap(st)
    @test a.species[1].x[1][1:8] == (0.5:1:7.5) .+ 1 / 16
    @test a.species[1].x[1][9:10] == [1 / 32, 0.0]
    @test a.species[1].tag[9:10] == [9, 9]
    @test a.outflow.cumulative.exits[1][2].count == 1
    @test a.injection.remaining[1][1] == 1
    check_fixed_clock(st, snap, cuda_axial_open_hall_host_diagnostics)
    other = replay(st, build, snap)
    step!(other)
    step!(st)
    @test isequal(snap(other), snap(st))
    @test snap(other).injection.remaining[1][1] == 0
    limited = build(1)
    before = snap(limited)
    @test_throws ArgumentError step!(limited)
    @test isequal(snap(limited), before)
end

@testset "Periodic vacuum wave in both transverse polarizations" begin
    phase = (π / 4) .* (0:7)
    E = (sin.(phase), cos.(phase))
    build() = cuda_yee_em_stepper((8,), (8.0,); dt = 1 / 8, c = 2, E)
    st = build()
    snap = cuda_yee_em_host_snapshot
    angle = 2asin(0.25sin(π / 8))
    for j = 1:4
        step!(st)
        a = snap(st)
        α = cos(j * angle)
        β = (1 / 8) * sin(j * angle) * (1 + cos(angle)) / (2sin(angle))
        for d = 1:2
            @test a.fields.E[d] ≈ α .* E[d] atol = 1e-14
            Δ = circshift(E[3-d], -1) - E[3-d]
            @test a.fields.B[d] ≈ (d == 1 ? β : -β) .* Δ atol = 1e-14
        end
    end
    check_fixed_clock(st, snap, cuda_yee_em_host_diagnostics)
    replay(st, build, snap)
end

@testset "Slab gyrokinetics, cancelling rings and anisotropic susceptibility" begin
    function build(offset = 0.0)
        ion = GyrocentreSet{Float64}(2; q = 1.0, m = 1.0)
        electron = GyrocentreSet{Float64}(2; q = -1.0, m = 1.0)
        for ps in (ion, electron)
            ps.X[1] .= [1.0, 3.0]
            ps.X[2] .= [2.0, 1.0]
            ps.X[3] .= [4.98, 1.0]
            ps.vpar .= [0.5, -0.25]
            ps.mu .= [1 / 8, 0.0]
            ps.weight .= 1
        end
        electron.X[1][1] += offset
        electron.X[3][2] += offset
        cuda_slab_gyrokinetic_pic(
            (5, 5, 5),
            (5.0, 5.0, 5.0),
            [ion, electron];
            B0 = 1.0,
            permittivity = 1.0,
            dt = 1 / 8,
            nring = 8,
        )
    end
    st = build()
    step!(st)
    snap = cuda_slab_gyrokinetic_snapshot
    a = snap(st)
    r = slab_gyrokinetic_diagnostics(st)
    @test all(iszero, a.fields.rho) && all(iszero, a.fields.phi)
    @test r.perpendicular_energy == 0.25
    @test r.parallel_energy == 5 / 16
    @test r.energy == r.initial_energy
    for p in a.species
        @test p.X[3] ≈ mod.([4.98 + 1 / 16, 1 - 1 / 32], 5.0) atol = 2e-15
    end
    other = build(0.125)
    step!(other)
    a = snap(other)
    @test slab_gyrokinetic_diagnostics(other).polarization_energy > 0
    for d in (1, 3)
        # For the first harmonic the gyrokinetic polarization contributes
        # 4/125 to the transverse susceptibility and zero longitudinally.
        function mode(f)
            values = reshape(f, 5, 5, 5)
            return sum(values[c] * cispi(-2 * (c[d] - 1) / 5) for c in CartesianIndices(values))
        end
        k2 = (2π / 5)^2
        @test abs(mode(a.fields.rho)) > 0.01
        @test mode(a.fields.phi) * k2 * (d == 1 ? 1 + 4 / 125 : 1) ≈ mode(a.fields.rho) atol = 1e-13
    end
    replay(other, () -> build(0.125), snap; edit! = s -> s.previous[2].vpar[1] += 0.25)
end

@testset "Solid torus, contained flight and grounded reaction" begin
    mesh = ToroidalSolidGrid((2, 8); R0 = 3, a = 1, T = Float64)
    function build(q = 0.0, speed = 0.25)
        ps = ParticleSet{3,Float64}(1; q, m = 1)
        foreach(a -> fill!(a, 0.0), ps.x)
        ps.v[1][1] = speed
        ps.v[2][1] = 0.5
        ps.v[3][1] = -0.25
        ps.weight[1] = 1
        cuda_toroidal_solid_electrostatic_stepper(mesh, ps; dt = 1 / 8)
    end
    st = build()
    snap = cuda_toroidal_solid_electrostatic_host_snapshot
    step!(st)
    a = snap(st)
    motion = only(a.state.motion)
    X, Y = 3 + 1 / 32, 1 / 16
    @test only(motion.x[1]) ≈ hypot(X, Y) - 3 atol = 1e-15
    @test only(motion.x[2]) == -1 / 32
    @test only(motion.x[3]) ≈ atan(Y, X) / (2π) atol = 1e-15
    @test only(motion.velocity[1]) ≈ (X / 4 + Y / 2) / hypot(X, Y) atol = 1e-15
    @test cuda_toroidal_solid_electrostatic_host_diagnostics(st).toroidal_angular_momentum == 1.5
    st.opening_time = -1.0
    @test_throws "opening time differs" snap(st)
    @test_throws "opening time differs" step!(st, 0)
    @test_throws "opening time differs" step!(st)
    st.opening_time = a.opening_time
    @test isequal(snap(st), a)
    charged = build(1.0)
    step!(charged)
    r = cuda_toroidal_solid_electrostatic_host_diagnostics(charged)
    @test r.field_energy > 0 && r.particle_charge == 1
    @test sum(r.grounded_wall_reaction) ≈ -1 atol = 1e-12
    @test r.free_residual <= r.certified_free_residual
    @test r.total_energy_change ==
          r.opening_kick_work +
          r.drift_materialization_work +
          r.closing_kick_work +
          r.field_energy_change
    replay(charged, () -> build(1.0), snap; edit! = s -> s.state.motion[1].drifted[1][1] += 0.25)
    wall = build(0.0, 10.0)
    before = snap(wall)
    @test_throws ArgumentError step!(wall)
    @test isequal(snap(wall), before)
end

@testset "Adaptive vacuum kicks on two levels and transfer" begin
    function mesh(refinements)
        CartesianAMRHierarchy(
            (3, 3, 3),
            (3.0, 3.0, 3.0),
            refinements;
            periodic = (true, true, true),
        )
    end
    top = AdaptiveYeeTopology(mesh(((0, (2, 2, 2)),)))
    options = (dt = 1 / 2048, permittivity = (2, 3, 4), permeability = (1, 2, 3))
    @test_throws "kick interval exceeds" cuda_adaptive_maxwell_multirate(
        top;
        options...,
        dt = 1 / 128,
    )
    e = zeros(length(top.edges))
    b = Float64.(adaptive_yee_curl(top, [sin(i) for i in eachindex(e)]))
    build() = init!(cuda_adaptive_maxwell_multirate(top; options...), e, b)
    st = build()
    serial = init!(AdaptiveMaxwellMultirate(top; options...), e, b)
    # Remesh and retiming records are structs whose default equality
    # compares array identity. Compare all their stored fields by value.
    byvalue(v) =
        NamedTuple{fieldnames(typeof(v))}(ntuple(i -> getfield(v, i), fieldcount(typeof(v))))
    function snap(target)
        a = cuda_adaptive_maxwell_snapshot(target)
        r = byvalue(a.remesh)
        return merge(a, (remesh = merge(r, (entries = map(byvalue, r.entries),)),))
    end
    for j = 1:2
        step_maxwell!(st)
        step_maxwell!(serial)
        r = adaptive_maxwell_diagnostics(st; cochains = true)
        reference = adaptive_maxwell_diagnostics(serial)
        @test r.electric ≈ Float64.(reference.electric) atol = 2e-10
        @test r.magnetic ≈ Float64.(reference.magnetic) atol = 2e-10
        @test r.energy == r.initial_energy + r.evolution_work
        @test maximum(abs, r.magnetic_gauss) < 1e-12
        @test maximum(abs, r.electric_gauss) < 1e-10
        @test r.finest_step == 2j
    end
    regrid!(st, mesh(()))
    r = adaptive_maxwell_diagnostics(st; cochains = true)
    @test r.regrid_count == 1
    @test r.energy == r.initial_energy + r.evolution_work + r.mesh_work
    @test maximum(abs, r.magnetic_gauss) < 1e-12
    step_maxwell!(st)
    other = replay(st, build, snap)
    step_maxwell!(st)
    step_maxwell!(other)
    @test isequal(snap(st), snap(other))
    legacy_top = AdaptiveYeeTopology(mesh(((0, (2, 2, 2)),)); legacy_numbering = true)
    legacy() = init!(cuda_adaptive_maxwell_multirate(legacy_top; options...), e, b)
    old = legacy()
    step_maxwell!(old)
    regrid!(old, mesh(()))
    step_maxwell!(old)
    @test snap(st).configuration.origin.geometry_policy === :leaf_local_order_v2
    @test !haskey(snap(old).configuration.origin, :geometry_policy)
    mktempdir() do dir
        path = joinpath(dir, "geometry")
        for (src, target, required) in ((old, st, true), (st, old, false))
            before = snap(target)
            save_checkpoint(path, src)
            @test_throws "legacy_numbering=$required" load_checkpoint!(target, path)
            @test isequal(snap(target), before)
        end
    end
    restored = replay(old, legacy, snap)
    step_maxwell!(old)
    step_maxwell!(restored)
    @test isequal(snap(old), snap(restored))
end

@testset "Guide-field Hall induction against the SBP adjoint" begin
    # With uniform density, zero axial flow and a constant transverse
    # velocity, the ideal tangential field contributes no curl.
    ps = line(0.5:1:7.5; transverse = 0.5)
    dt = 1 / 32
    guide = 0.25
    by = cospi.((0:8) ./ 8) ./ 8
    B = map(device, (by, zeros(9)))
    model = HybridModel(IsothermalElectrons(0.125); nfloor = 1e-8)
    st = init!(cuda_axial_open_hall(9, 8.0, model, [ps]; dt, B, guide_field = guide))
    D = zeros(9, 9)
    D[1, 1:2] .= D[9, 8:9] .= [-1.0, 1.0]
    for i = 2:8
        D[i, i-1], D[i, i+1] = -0.5, 0.5
    end
    H = Diagonal([0.5; ones(7); 0.5])
    L = -guide .* (H \ (D' * H * D))
    # RK4 stability polynomial evaluated on the complex field By+iBz.
    A = -im * dt .* L
    b = (I + A + A^2 / 2 + A^3 / 6 + A^4 / 24) * by
    step!(st)
    a = cuda_axial_open_hall_host_snapshot(st)
    @test a.fields.B[1] == fill(guide, 9)
    @test a.fields.B[2] ≈ real.(b) atol = 2e-14
    @test a.fields.B[3] ≈ imag.(b) atol = 2e-14
    @test maximum(abs, a.fields.B[3]) > 1e-5
    @test abs(a.last.field.hall.sbp_defect) < 1e-15
end

@testset "A small positive axial coordinate must retain its CIC displacement" begin
    dx, x = 0x1p100, 0x1p-1000
    function build(z)
        ps = line([z, dx, 2dx, 3dx, 4dx])
        copyto!(ps.weight, [0x1p970, 0x1p-130, dx, dx, dx])
        model = HybridModel(IsothermalElectrons(0.0); nfloor = 0x1p-250)
        cuda_axial_open_hall(5, 4dx, model, [ps]; dt = 1 / 32)
    end
    # Node two should get equal contributions from the first two
    # particles. The first vanishes if x/dx rounds to zero.
    @test iszero(x / dx)
    @test (0x1p970 * x) / dx^2 == 0x1p-230
    @test_throws ArgumentError init!(build(x))
    snap = cuda_axial_open_hall_host_snapshot
    @test snap(init!(build(dx * floatmin(Float64)))).fields.n[2] == 0x1p-152
    st = init!(build(0.0))
    before = snap(st)
    @test before.fields.n[2] == 0x1p-230
    mktempdir() do dir
        raw, archive = joinpath(dir, "raw"), joinpath(dir, "archive")
        save_checkpoint(raw, st)
        archive_run(archive, st; rng_seed = 0)
        bad = deepcopy(before)
        only(bad.species).x[1][1] = x
        serialize(raw, bad)
        save_run(archive, bad, load_run(archive).meta)
        for (restore!, file) in ((load_checkpoint!, raw), (load_archive!, archive))
            @test_throws "lost a CIC coordinate" restore!(st, file)
            @test isequal(snap(st), before)
        end
    end
end
