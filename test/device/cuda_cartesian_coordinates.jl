using HybridPlasmaPIC, Test, Main.TestSupport
using Serialization: serialize
import CUDA
CUDA.functional() && CUDA.cuFFT.functional() || error("NVIDIA GPU and cuFFT required")
CUDA.allowscalar(false)
const cu = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
device(x::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(x)
device(p::ParticleSet{D,T}) where {D,T} = ParticleSet{D,T}(
    map(device, p.x),
    map(device, p.v),
    device(p.weight),
    device(p.id),
    device(p.tag),
    p.q,
    p.m,
)
snapshot(st) = cuda_hybrid_host_snapshot(st)

function lattice(dims::NTuple{D}, extra = false) where {D}
    ps = ParticleSet{D,Float32}(prod(dims) + extra)
    for (j, I) in enumerate(CartesianIndices(dims)), d = 1:D
        ps.x[d][j] = I[d] - 1
    end
    ps.id .= eachindex(ps.weight)
    return ps
end

@testset "A compensated coordinate decides a nearest-node tie" begin
    function make(extra; coordinates = :compensated)
        ps = lattice((4,), extra)
        if extra
            ps.x[1][5] = 0.5f0
            ps.v[1][5] = -2.0f0^(-24)
        end
        return cuda_hybrid_stepper(
            (4,),
            (4.0f0,),
            HybridModel(IsothermalElectrons(0.0f0)),
            device(ps);
            dt = 0.125f0,
            shape = NGP(),
            particle_coordinates = coordinates,
        )
    end
    @test_throws ArgumentError make(true; coordinates = :unknown)
    @test_throws ArgumentError cuda_hybrid_stepper(
        (4,),
        (4.0,),
        HybridModel(IsothermalElectrons(0.0)),
        device(ParticleSet{1,Float64}(4));
        dt = 0.125,
        particle_coordinates = :compensated,
    )
    st = init!(make(true))
    opening = snapshot(st)
    @test opening.schema == 20
    @test opening.fields.n == Float32[1, 2, 1, 1]
    @test all(iszero, only(opening.offsets)[1])
    saved = snapshot(step!(st))
    @test only(saved.species).x[1][5] === 0.5f0
    @test only(saved.offsets)[1][5] == -2.0^(-27)
    @test saved.fields.n == Float32[2, 1, 1, 1]
    @test snapshot(step!(init!(make(true; coordinates = nothing)))).fields.n == opening.fields.n
    @test isequal(snapshot(step!(st; dt = 0)), saved)
    @test_throws ArgumentError step!(st; dt = -1)
    @test isequal(snapshot(st), saved)
    in_directory() do dir
        raw, archive = joinpath(dir, "raw"), joinpath(dir, "archive")
        for (record, remainder) in ((opening, -2.0^(-27)), (saved, NaN), (saved, 1.0), (saved, 0.0))
            damaged = deepcopy(record)
            only(damaged.offsets)[1][5] = remainder
            serialize(raw, damaged)
            @test_throws ArgumentError load_checkpoint!(st, raw)
            @test isequal(snapshot(st), saved)
        end
        bad = deepcopy(saved)
        serialize(raw, (; bad..., offsets = [(bad.fields.n,)]))
        @test_throws ArgumentError load_checkpoint!(st, raw)
        @test isequal(snapshot(st), saved)
        save_checkpoint(raw, st)
        archive_run(archive, st; rng_seed = 0)
        @test_throws ArgumentError load_checkpoint!(make(true; coordinates = nothing), raw)
        next = snapshot(step!(st; dt = 0.25f0))
        for (reader, path) in ((load_checkpoint!, raw), (load_archive!, archive))
            dest = init!(make(false))
            reader(dest, path)
            @test isequal(snapshot(dest), saved)
            @test isequal(snapshot(step!(dest; dt = 0.25f0)), next)
        end
        @test all(iszero, only(snapshot(init!(st)).offsets)[1])
    end
end

@testset "A negative displacement approaches the seam from below" begin
    ps = lattice((4, 4))
    ps.v[1] .= -2.0f0^(-24)
    st = init!(
        cuda_hybrid_stepper(
            (4, 4),
            (4.0f0, 4.0f0),
            HybridModel(IsothermalElectrons(0.0f0)),
            device(ps);
            dt = 0.125f0,
            shape = CIC(),
            particle_coordinates = :compensated,
        ),
    )
    s = snapshot(step!(st))
    @test only(s.species).x[1][1] === 0.0f0
    @test only(s.offsets)[1][1] == -2.0^(-27)
    @test s.fields.n == ones(Float32, 4, 4)
    # Unit field on the last x plane. The first particle sees the
    # missing distance to the seam along x, in units of cell width.
    field = zeros(Float32, 4, 4)
    field[4, :] .= 1
    cu._ch_scope(st) do
        m = only(st.motion)
        chart = cu._cx_chart(st, only(st.species).x, m, :accepted)
        cu._cx_gather!(st, m, chart, st.fields, map(device, (field, field, field)))
        @test all(a -> Array(a)[1] == 2.0f0^(-27), m.Ep)
    end
end

@testset "A seam tail below the spacing of the Float64 width $shape" for shape in (CIC(), PCS())
    dims = (4, 4)
    ps = lattice(dims)
    fill!(ps.v[1], -2.0f0^(-57))
    if shape isa CIC
        ps.weight[1] = 2.0f0^60
    end
    st = init!(
        cuda_hybrid_stepper(
            dims,
            Float32.(dims),
            HybridModel(IsothermalElectrons(0.0f0)),
            device(ps);
            dt = 0.125f0,
            shape,
            particle_coordinates = :compensated,
        ),
    )
    s = snapshot(step!(st))
    @test only(s.species).x[1][1] === 0.0f0
    @test only(s.offsets)[1][1] == -2.0^(-60)
    # The first particle has weight 2^60 in the CIC scatter. Its left
    # neighbor receives one extra unit on top of the ordinary lattice.
    if shape isa CIC
        @test s.fields.n[4, 1] == 2.0f0
    end
    field = zeros(Float32, dims)
    plane = shape isa CIC ? 4 : 3
    field[plane, :] .= 2.0f0^90
    expected = shape isa CIC ? 2.0f0^30 : Float32(2.0^(-90) / 6)
    cu._ch_scope(st) do
        m = only(st.motion)
        chart = cu._cx_chart(st, only(st.species).x, m, :accepted)
        cu._cx_gather!(st, m, chart, st.fields, map(device, (field, field, field)))
        @test all(a -> Array(a)[1] == expected, m.Ep)
    end
    in_directory() do dir
        raw = joinpath(dir, "raw")
        save_checkpoint(raw, st)
        load_checkpoint!(st, raw)
        @test isequal(snapshot(st), s)
    end
end

@testset "Compensated tensor shapes and closure restart $name" for (name, dims, shape, idx) in (
    (:scaled, (4, 4, 4), TSC(), 36),
    (:conducting, (4, 4), PCS(), 34),
    (:cgl, (4, 4), CIC(), 33),
    (:mixture, (4, 4), TSC(), 24),
)
    function make()
        ps = lattice(dims)
        ps.v[1] .= -2.0f0^(-24)
        B = map(device, (ones(Float32, dims), zeros(Float32, dims), zeros(Float32, dims)))
        rows = name == :mixture ? [device(ps), device(ps)] : [device(ps)]
        model, options = if name == :scaled
            HybridModel(PolytropicElectrons(0.5f0, 1.0f0, 1.5f0)), (; polytropic_power = :scaled)
        elseif name == :conducting
            closure = ConductingElectrons(2.0f0; κ = 0.125f0)
            HybridModel(closure),
            (; heat_operator = :paired_faces, pe = device(ones(Float32, dims)))
        elseif name == :cgl
            HybridModel(CGLElectrons(0.25f0, 0.125f0, 1.0f0, 1.0f0)), (;)
        else
            HybridModel(IsothermalElectrons(0.0f0); η = 1 / 16), (; species_drag = :charge_weighted)
        end
        return cuda_hybrid_stepper(
            dims,
            Float32.(dims),
            model,
            rows;
            dt = 0.125f0,
            shape,
            B,
            particle_coordinates = :compensated,
            options...,
        )
    end
    st = init!(make())
    in_directory() do dir
        raw = joinpath(dir, "raw")
        for _ = 1:2
            s = snapshot(st)
            @test s.schema == idx
            tails = name == :cgl ? s.gyrotropic.offsets : s.offsets
            @test length(tails) == length(s.species)
            @test all(r -> r[1][1] == -s.step * 2.0^(-27), tails)
            @test all(==(Float32(length(tails))), s.fields.n)
            save_checkpoint(raw, st)
            reader = make()
            load_checkpoint!(reader, raw)
            @test isequal(snapshot(reader), s)
            @test isequal(snapshot(step!(reader)), snapshot(step!(st)))
        end
    end
end

@testset "An interior knot displaced by less than one Float64 ulp" begin
    for (shape, index, expected) in (
        (NGP(), 4, 1.0f0),
        (CIC(), 3, 2.0f0^30),
        (TSC(), 3, 2.0f0^(-31)),
        (PCS(), 2, Float32(2.0^(-90) / 6)),
    )
        ps = lattice((8,), true)
        ps.x[1][end] = shape isa Union{NGP,TSC} ? 3.5f0 : 3.0f0
        ps.v[1][end] = -2.0f0^(-57)
        # Give the outer spline node a normal momentum even at the midpoint.
        ps.weight[end] =
            shape isa CIC ? 2.0f0^60 : shape isa TSC ? 2.0f0^121 : shape isa PCS ? 2.0f0^120 : 1.0f0
        st = init!(
            cuda_hybrid_stepper(
                (8,),
                (8.0f0,),
                HybridModel(IsothermalElectrons(0.0f0)),
                device(ps);
                dt = 0.125f0,
                shape,
                particle_coordinates = :compensated,
            ),
        )
        s = snapshot(step!(st))
        @test only(s.offsets)[1][end] == -2.0^(-60)
        # At displacement -t the extra marker contributes 1, t, t²/2
        # or t³/6. Only the cubic tail stays below one ulp of the lattice.
        if !(shape isa PCS)
            @test s.fields.n[index] == 2.0f0
        end
        field = zeros(Float32, 8)
        field[index] = shape isa NGP ? 1.0f0 : 2.0f0^90
        cu._ch_scope(st) do
            m = only(st.motion)
            chart = cu._cx_chart(st, only(st.species).x, m, :accepted)
            cu._cx_gather!(st, m, chart, st.fields, map(device, (field, field, field)))
            @test all(a -> Array(a)[end] == expected, m.Ep)
        end
        in_directory() do dir
            raw = joinpath(dir, "raw")
            save_checkpoint(raw, st)
            load_checkpoint!(st, raw)
            @test isequal(snapshot(st), s)
            if !(shape isa PCS)
                damaged = deepcopy(s)
                only(damaged.offsets)[1][end] = 0.0
                serialize(raw, damaged)
                @test_throws ArgumentError load_checkpoint!(st, raw)
                @test isequal(snapshot(st), s)
            end
        end
    end
end

@testset "A flight ends on one side of a nonrepresentable knot" begin
    # The represented spacing on [0,1) is Float32(1/5). Starting
    # from 1/2, the exact flight ends 2^-73 below 2.5dx. Starting
    # from Float32(3/5), the reverse flight ends 2^-72 above 3dx.
    h = ldexp(1.0f0 - eps(1.0f0), -15)
    for (shape, index) in ((NGP(), 3), (CIC(), 5), (TSC(), 2), (PCS(), 1))
        half = shape isa Union{NGP,TSC}
        x = half ? 0.5f0 : 0.6f0
        v = ldexp(nextfloat(1.0f0), -12) * (half ? 1 : -2)
        ps = lattice((5,), true)
        ps.x[1] ./= 5
        ps.x[1][end] = x
        # Keep all lattice momenta normal even at the outer spline node.
        fill!(ps.v[1], 0.25f0)
        ps.v[1][end] = v
        st = init!(
            cuda_hybrid_stepper(
                (5,),
                (1.0f0,),
                HybridModel(IsothermalElectrons(0.0f0)),
                device(ps);
                dt = h,
                shape,
                particle_coordinates = :compensated,
            ),
        )
        s = snapshot(step!(st))
        move = Float64(h) * Float64(v)
        @test only(s.offsets)[1][end] == move
        @test Array(only(st.motion).offsets.middle[1])[end] == move / 2
        if shape isa NGP
            @test s.fields.n == Float32[5, 5, 10, 5, 5]
        end
        distance = (half ? 2.0^(-73) : 2.0^(-72)) / Float64(0.2f0)
        weight =
            shape isa NGP ? 1.0 :
            shape isa CIC ? distance : shape isa TSC ? distance^2 / 2 : distance^3 / 6
        field = zeros(Float32, 5)
        field[index] = 2.0f0^100
        cu._ch_scope(st) do
            m = only(st.motion)
            chart = cu._cx_chart(st, only(st.species).x, m, :accepted)
            cu._cx_gather!(st, m, chart, st.fields, map(device, (field, field, field)))
            @test Array(m.Ep[1])[end] == Float32(weight * field[index])
        end
    end
end
