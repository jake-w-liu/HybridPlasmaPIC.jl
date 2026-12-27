# Independent two-dimensional mode transfer matrices for a conducting
# cavity. Each interval is below the fixed-step vacuum stability bound.
include("cuda_pec_midpoint.jl")

function mode_matrix(z, midpoint)
    if midpoint
        return [1-z^2/4 z; -z 1-z^2/4] / (1 + z^2 / 4)
    end
    return [1-z^2/2 z; -z*(1-z^2/4) 1-z^2/2]
end

function extreme_mode(midpoint, schedule)
    n = 16
    shape = sinpi.((n - 1) .* (0:n) ./ n)
    omega = 2sinpi((n - 1) / (2n))
    controls = midpoint ? (; SOLVE..., max_iterations = 256) : nothing
    st = cuda_yee_pec_em_stepper(
        (n,),
        (Float64(n),),
        beam(n, 0, 1, 0.0);
        dt = first(schedule),
        c = 1.0,
        E = (shape, zeros(n + 1)),
        implicit = controls,
        variable_dt = true,
    )
    initial = cuda_yee_em_host_diagnostics(st).field_energy
    m = mode_matrix(omega * schedule[2], midpoint) * mode_matrix(omega * schedule[1], midpoint)
    radius = maximum(abs, eigvals(m))
    error = 0.0
    ratio = 1.0
    for k = 1:12
        for h in schedule
            @test h < maxwell_cfl(st)
            step!(st, h)
        end
        ratio = cuda_yee_em_host_diagnostics(st).field_energy / initial
        expected = sum(abs2, (m^k)[:, 1])
        error = max(error, abs(ratio / expected - 1))
    end
    println((; midpoint, schedule, radius, ratio, error))
    @test error < 1e-10
    if midpoint
        @test abs(ratio - 1) < 1e-10
    elseif schedule[1] == schedule[2]
        @test 0.5 < ratio <= 1 + 1e-10
    else
        # Known parametric instability. The oracle detects the danger
        # independently of any device implementation or runtime failure.
        @test radius > 1.5 && ratio > 1000
    end
end
@testset "Near-cutoff vacuum response" begin
    for midpoint in (false, true), schedule in ((11 / 16, 11 / 16), (1 / 2, 7 / 8))
        extreme_mode(midpoint, schedule)
    end
end
