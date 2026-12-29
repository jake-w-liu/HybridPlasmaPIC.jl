include("common.jl")
const X = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
const snap = cuda_yee_em_host_snapshot
const diagnose = cuda_yee_em_host_diagnostics
@assert realpath(pathof(HybridPlasmaPIC)) == realpath("src/HybridPlasmaPIC.jl")
@assert Threads.nthreads() == BLAS.get_num_threads() == 1
@testset "Fresh route. Spectral-initialized plasma oscillator with a static uniform residual" begin
    for T in (Float64, Float32)
        errors = Float64[]
        for steps in (2, 4, 8)
            n = 17
            p = pop(T; q = -1, n = n, x = 0:n-1, weight = 1)
            E = map(dev, (zeros(T, n), fill(T(1 / 4), n), fill(T(-1 / 8), n)))
            st = init!(
                cuda_yee_em_stepper(
                    (n,),
                    (T(n),),
                    p;
                    dt = T(1 / steps),
                    subcycles = 2,
                    boris_certificate = :particle,
                    current_correction = :longitudinal,
                    background_charge = T(1.25),
                    E,
                ),
            )
            @test all(==(T(1 / 4)), Array(st.fields.rho))
            @test iszero(diagnose(st).projected_gauss_error)
            addr() = sort(UInt.(pointer.(X._cye_owned(st))))
            old = addr()
            for i = 1:steps
                step!(st)
                @test addr() == old
            end
            s = snap(st)
            d = diagnose(st)
            @test d.step == steps && isone(d.time)
            @test d.last_field_work_residual + d.last_particle_work_residual ==
                  d.last_total_energy_change
            Q = Rational{BigInt}
            oldf = s.previous
            work = zero(Q)
            for k = 1:2
                nxt = k == 1 ? first(s.subcycle_history.fields) : s.fields
                current = s.subcycle_history.impulses[k]
                work += sum(
                    Q(current[c][i]) * (Q(oldf.E[c][i]) + Q(nxt.E[c][i])) / 2 for i = 1:n, c = 1:3
                )
                oldf = nxt
            end
            @test d.last_source_work == work
            @test d.last_field_work_residual == d.last_field_change + work
            @test d.last_particle_work_residual == d.last_kinetic_change - work
            @test iszero(d.projected_gauss_error)
            @test iszero(d.last_charge_continuity_error)
            @test iszero(d.last_current_correction_work)
            @test all(iszero, s.fields.E[1])
            θ = 4steps * asin(1 / (4steps))
            push!(errors, abs(4Float64(s.fields.E[2][1]) - cos(1.0)))
            @test maximum(abs, 4 .* s.fields.E[2] .- cos(θ)) <= 8eps(T)
            @test maximum(abs, 8 .* s.fields.E[3] .+ cos(θ)) <= 8eps(T)
            if steps == 8
                data = CUDA.@profile external = false step!(st)
                samples = Dict{String,Vector{Int}}()
                for i in eachindex(data.device.name)
                    name = strip(data.device.name[i])
                    startswith(name, "[copy ") || continue
                    push!(get!(samples, name, Int[]), Int(data.device.size[i]))
                end
                receipts = Dict(k => (length(v), sum(v), maximum(v)) for (k, v) in samples)
                @show T receipts
                @test !isempty(receipts)
                @test all(last(r) <= 24 for (k, r) in receipts if !occursin("device to device", k))
                report = CUDA.@timed step!(st)
                println(
                    "resident ",
                    (;
                        T,
                        storage = sum(sizeof, X._cye_owned(st)),
                        time = report.time,
                        cpu = report.cpu_bytes,
                        gpu = report.gpu_bytes,
                    ),
                )
                @test addr() == old
                @test all(
                    a -> a isa CUDA.CuArray && CUDA.device(a) == CUDA.device(),
                    X._cye_owned(st),
                )
            end
        end
        @show T errors errors[1:end-1] ./ errors[2:end]
        @test all(q -> 3.7 < q < 4.3, errors[1:end-1] ./ errors[2:end])
    end
end
@testset "PEC-free standing wave and fixed-step energy" begin
    for n in (7, 11, 17, 32)
        θ = 2asin(0.25sinpi(1 / n))
        ey = sinpi.(2 .* (0:n-1) ./ n)
        vac = cuda_yee_em_stepper((n,), (Float64(n),); dt = 0.25, E = (ey, zeros(n)))
        old = diagnose(vac)
        for k = 1:17
            step_maxwell!(vac, 0.25)
        end
        after = diagnose(vac)
        @test maximum(abs, Array(vac.fields.E[1]) .- cos(17θ) .* ey) < 60eps(Float64)
        @test abs(after.modified_energy - old.modified_energy) <
              old.modified_energy * 20eps(Float64)
        @test after.time == 17 / 4
    end
end
