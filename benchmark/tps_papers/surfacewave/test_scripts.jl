# Run on request: benchmarks.yml with the input `tps_papers`.
module SurfaceWaveTableContracts
using Test
include("verify_peak.jl")
module PanelInputs
include("panels.jl")
end

@testset "TPS surface peak uses all and only counted coordinates" begin
    mesh = broad_mesh()
    ks = collect(mesh.K)
    broad = [
        (;
            angle = a,
            K = k,
            ordinary = 0.0,
            hybrid = Float64(a == 90 && k in ks[6:7]),
            maxstep = 0.07,
            samples = 451,
            min_hybrid = 0.03,
            min_ordinary = 0.01,
        ) for a in mesh.angles for k in ks
    ]
    roots = [
        (angle = 90, K = k, mode = 2, omega_r = 0.0, growth = k / 3, residual = 0.0) for
        k in ks[6:7]
    ]
    peaks = [(; angle = a) for a in (60, 75, 90)]
    @test isnothing(check_screen(reverse(broad), reverse(roots), reverse(peaks)))
    @test_throws "missing counted" check_screen(broad, roots[2:end], peaks)
    @test_throws "broad coordinate" check_screen([broad[2]; broad[2:end]], roots, peaks)
    @test_throws "uncounted" check_screen(broad, [merge(roots[1], (; mode = 1)), roots[2]], peaks)
    @test_throws "unresolved growing" check_screen(
        broad,
        [merge(roots[1], (; growth = 1e-8)), roots[2]],
        peaks,
    )
end

@testset "TPS panel pairs both directions at the same spread" begin
    ks = PanelInputs.principal_tm_mesh()
    data = [
        (U = 0.65, d = 0.9, alpha = 1, c = 400, k = s * k, gamma = 3 + s) for k in ks for
        s in (-1, 1)
    ]
    pairs = PanelInputs.maxwell_ratios(reverse(data))
    @test [p.tm_ratio for p in pairs] == fill(2, length(ks))
    @test_throws "Maxwell coordinates" PanelInputs.maxwell_ratios(
        [merge(data[1], (; d = 0.75)); data[2:end]],
    )
end

@testset "TPS pulse panel coordinates precede normalization and strides" begin
    data = [(; alpha = 1, sign = -1, t) for t in range(0.0; step = 0.05, length = 4401)]
    @test PanelInputs.base_trace(data, 1, -1) == data
    for bad in (data[2:end], reverse(data), [data[1]; merge(data[2], (t = 0.06,)); data[3:end]])
        @test_throws "base pulse time" PanelInputs.base_trace(bad, 1, -1)
    end
end
end
