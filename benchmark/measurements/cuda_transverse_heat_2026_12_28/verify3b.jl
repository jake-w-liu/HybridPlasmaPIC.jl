@testset "Permutation and exponent sweep" begin
    for T in (Float32, Float64)
        n = (9, 9, 9)
        b = ntuple(_ -> zeros(T, n), 3)
        g = map(similar, b)
        for i = 1:prod(n)
            d = mod1(i, 3)
            j, k = mod1(i + 1, 3), mod1(i + 2, 3)
            for c = 1:3
                b[c][i] =
                    T((1 + mod((i + 3c)^2, 13)) / 8 + ldexp(1.0, -12 - c)) * (-1)^mod(i + c, 2)
            end
            g[d][i] = T((-1)^i * ldexp(1.0, -(55 + i % 55)))
            g[j][i] = b[k][i]
            g[k][i] = -b[j][i]
        end
        B = map(resident, b)
        unit = resident(ones(T, n))
        for limited in (false, true)
            gradients = map(a -> resident(complex.(a)), g)
            status = resident(zeros(Int64, 3))
            if limited
                CUDA.@cuda threads = 256 blocks = 3 cu._cx_limited_flux!(
                    status,
                    gradients,
                    B,
                    unit,
                    unit,
                    0.0,
                    3.0,
                    1.0,
                    1.0,
                    false,
                    1.0,
                    one(T),
                    prod(n),
                )
            else
                CUDA.@cuda threads = 256 blocks = 3 cu._cx_tensor_flux!(
                    status,
                    gradients,
                    B,
                    zero(T),
                    T(3),
                    one(T),
                    prod(n),
                )
            end
            @test iszero(Array(status))
            q = map(a -> real.(Array(a)), gradients)
            worst = 0.0
            for i = 1:prod(n)
                u = map(a -> BigFloat(a[i]), b)
                v = map(a -> BigFloat(a[i]), g)
                raw = 3 .* (v .- u .* (sum(u .* v) / sum(abs2, u)))
                expected = limited ? raw ./ (1 + sqrt(sum(abs2, raw))) : raw
                for d = 1:3
                    worst = max(worst, Float64(abs(q[d][i] / expected[d] - 1)))
                end
            end
            println(
                T,
                " capped=",
                limited,
                " components=",
                3prod(n),
                " worst_relative=",
                worst,
                " eps=",
                worst / eps(T),
            )
            @test worst <= 96eps(T)
        end
    end
end
flush(stdout)
@testset "Difference in represented endpoints" begin
    found = 0
    n = (4, 4, 4)
    ion = ParticleSet{3,Float64}(prod(n))
    for i = 1:prod(n), d = 1:3
        ion.x[d][i] = CartesianIndices(n)[i][d] - 1
        ion.v[d][i] = 1 / 4
    end
    B = map(x -> resident(fill(Float64(x), n)), (1.11, 1.4142135623730951, 0.95))
    law = FieldAlignedConductingElectrons{Float64}(2; κ_parallel = 0, κ_perpendicular = 3)
    for sample = 1:128
        p = [
            1 + mod(13i + 11j + 5k + sample * (7i + 3j + k)^2, 97) / 29 for i = 1:4, j = 1:4,
            k = 1:4
        ]
        st = init!(
            cuda_hybrid_stepper(
                n,
                Float64.(n),
                HybridModel(law),
                resident(ion);
                dt = 1 / 16,
                shape = NGP(),
                B,
                pe = resident(p),
                heat_operator = :paired_faces,
            ),
        )
        s = cuda_hybrid_host_snapshot(step!(st))
        old = cu._ch_scope(st) do
            f = st.candidate
            cu._cx_evolve_pressure!(st, f.B, f.pe, st.fields.opening, st.last_dt, 2)
            (pe = Array(f.pe), B = map(Array, f.B))
        end
        if old.pe != s.fields.pe || old.B != s.fields.B
            found += 1
            @show sample maximum(abs, old.pe - s.fields.pe) count(old.pe .!= s.fields.pe)
            serialize("tmp/wrong-policy", (; s..., policy = 2))
            @test_throws "pressure replay" load_checkpoint!(st, "tmp/wrong-policy")
            @test isequal(s, cuda_hybrid_host_snapshot(st))
            break
        end
    end
    @show found
end
flush(stdout)
# Additional unmodified pressure, heat, restart policy and invalid-input controls.
include_string(
    Main,
    local_group(
        cartfile,
        "@testset \"Independent mixed Nyquist heat",
        "@testset \"Cartesian harmonic heat",
    ),
    "nyquist",
)
flush(stdout)
include_string(
    Main,
    local_group(cartfile, "@testset \"Out-of-plane fluxes", "# A cold state has no heat"),
    "out-of-plane",
)
flush(stdout)
include_string(
    Facing,
    local_group(facefile, "@testset \"Paired differences at", "@testset \"Face heat requires"),
    "old-history",
)
flush(stdout)
@testset "Alias, stream and transfer" begin
    for T in (Float32, Float64)
        caller = CUDA.stream()
        ctx = CUDA.context()
        st = init!(face(T; flow = true))
        before = cuda_hybrid_host_snapshot(st)
        ps = only(st.species)
        saved = ps.weight
        try
            ps.weight = ps.x[1]
            @test_throws "overlap" init!(st)
        finally
            ps.weight = saved
        end
        @test isequal(before, cuda_hybrid_host_snapshot(st))
        @test CUDA.stream() === caller && CUDA.context() === ctx
        step!(st)
        trace = (CUDA.@profile external = false step!(st)).device
        copies = Dict{Tuple{String,Int},Int}()
        for i in eachindex(trace.name)
            n = strip(trace.name[i])
            startswith(n, "[copy ") || continue
            key = (n, Int(trace.size[i]))
            copies[key] = get(copies, key, 0) + 1
        end
        @show T copies
        @test !isempty(copies)
        external = [
            bytes for ((name, bytes), k) in copies if !occursin("device to device", lowercase(name))
        ]
        @test !isempty(external) && maximum(external) <= 24
        @test CUDA.stream() === caller && CUDA.context() === ctx
    end
end

include("drift.jl")
