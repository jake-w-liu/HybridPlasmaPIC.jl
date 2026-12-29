# Cross a one-iteration control and a two-iteration candidate. Evaluate
# Maxwell and the independent three-point solution only after device work.
include("../setup.jl")
module Oracle
const root = joinpath(pwd(), "benchmark", "measurements", "implicit_dc_2026_12_28")
const file = joinpath(root, "beams", "reach", "paired", "storage.jl")
Base.include_string(@__MODULE__, first(split(read(file, String), "function pulse(T)")), file)
end

device(a::Array{T,D}) where {T,D} = CUDA.CuArray{T,D,CUDA.DeviceMemory}(a)
function empty_particles(T)
    p = ParticleSet{2,T}(0; q = 0, m = 1)
    return ParticleSet{2,T}(
        map(device, p.x),
        map(device, p.v),
        device(p.weight),
        device(p.id),
        device(p.tag),
        p.q,
        p.m,
    )
end
# Ask the current reader to recompute the same spectral-only map it
# uses for genuine earlier archives. Its failures must match the
# separately recorded run of the archived implementation.
const K = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
function earlier!(state, h)
    K._cpem_with_state(state) do
        K._cpem_boundary(state, state.species)
        dt = typeof(state.dt)(h)
        K._cpem_publish!(state, K._cpem_advance(state, dt; historical = true), dt)
    end
end

function sample(T, variable_dt)
    level = T(eps(T) / eps(Float64))
    c = T(T === Float32 ? 0x1p-20 : 0x1p-32)
    previous = storage = maxwell = 0
    error = zeros(2, 6)
    costs = zeros(2, 3)
    for axis = 1:2,
        location = 1:3,
        sign in (-1, 1),
        divisor in (64, 16, 8, 4, 2, 1),
        h in (1, 2, 4, 8, 16, 32)

        L = ntuple(d -> T(3 * (d == axis ? 0x1p58 : 0x1p-7)), 2)
        E = ntuple(_ -> zeros(T, 3, 3), 3)
        a = axis == 1 ? E[3] : transpose(E[3])
        a[:, 1] .= sign * eps(T) / divisor
        a[location, :] .= level
        build(budget) = init!(
            cuda_implicit_empic(
                (3, 3),
                L,
                empty_particles(T);
                dt = variable_dt ? 1 : h,
                variable_dt,
                c,
                E = map(device, E),
                max_iterations = budget,
            ),
        )
        old = build(1)
        former = try
            earlier!(old, h)
            previous += 1
            true
        catch e
            if e isa ArgumentError && occursin("category 8", e.msg)
                storage += 1
            elseif e isa ArgumentError && occursin("Maxwell residual", e.msg)
                maxwell += 1
            else
                rethrow()
            end
            @assert iszero(old.step) && map(Array, old.fields.E) == E
            false
        end
        one = build(1)
        accepted = step!(one; dt = h) === one
        @assert accepted && one.latest.iterations == 1
        st = build(2)
        elapsed = @timed CUDA.@allocated step!(st; dt = h)
        r = st.latest
        i = r.iterations
        @assert i == (accepted ? 1 : 2) && st.step == 1 && st.time == h
        @assert max(r.ampere, r.faraday, r.velocity) <= 64eps(T)
        @assert max(r.gauss, r.continuity, r.magnetic_divergence) <= 256eps(T)
        @assert all(iszero, r.work[1:4])
        @assert all(isfinite, r.work)
        if accepted
            @assert isequal(one.latest, r)
            for field in (:E, :B, :J, :Jraw)
                @assert isequal(
                    map(Array, getproperty(one.fields, field)),
                    map(Array, getproperty(st.fields, field)),
                )
            end
        end
        fields = cuda_implicit_em_host_snapshot(st).fields
        @assert all(
            x -> all(iszero, x),
            (fields.E[1], fields.E[2], fields.B[3], fields.J..., fields.Jraw..., fields.rho),
        )
        seed = BigFloat.(E[3])
        e = BigFloat.(fields.E[3])
        b = map(x -> BigFloat.(x), fields.B[1:2])
        k = map(v -> BigFloat(Array(v)[2]), st.g.k)
        bs = BigFloat(c)
        residual, divb = Oracle.equations(seed, e, b, h, bs, k)
        exactE, exactB = Oracle.exact_midpoint(seed, bs, h, k)
        deltaE = maximum(abs, e .- exactE)
        deltaB = maximum(d -> maximum(abs, b[d] .- exactB[d]), 1:2)
        energy = sum((e .- seed) .* (e .+ seed)) + bs^2 * sum(x -> sum(abs2, x), b)
        account = energy * BigFloat(st.g.volume) / 2
        mismatch = abs(account - r.work[5])
        @assert residual <= 64eps(T) && divb <= 256eps(T)
        @assert mismatch <= 32eps(Float64) * max(abs(account), abs(r.work[5]), floatmin(Float64))
        # The old admission classes remain separate for every measure.
        @assert i == 1
        @assert deltaB <= eps(T) / 8 && deltaE <= eps(T) / 4096
        i = former ? 1 : 2
        error[i, :] =
            max.(
                error[i, :],
                Float64.((
                    residual / eps(T),
                    divb / eps(T),
                    deltaE / eps(T),
                    deltaB / eps(T),
                    abs(energy) / sum(abs2, seed),
                    mismatch,
                )),
            )
        costs[i, 1] = max(costs[i, 1], elapsed.value)
        costs[i, 2] += elapsed.bytes
        costs[i, 3] += elapsed.time
    end
    @test storage + maxwell + previous == 432
    @test storage == (T === Float32 ? 42 : 0)
    @test maxwell == (T === Float32 ? 113 : 116)
    for i = 1:2
        println((;
            T,
            variable_dt,
            iterations = 1,
            former = i == 1 ? :passed : :refused,
            trials = i == 1 ? previous : storage + maxwell,
            storage,
            maxwell,
            values = error[i, :],
            costs = costs[i, :],
        ))
    end
    flush(stdout)
end
@testset "Vacuum proposals against separated modes" begin
    setprecision(BigFloat, 384) do
        for T in (Float32, Float64), variable in (false, true)
            sample(T, variable)
        end
    end
end
