# Run on request: benchmarks.yml with the input `tps_papers`.
module TPSOnsetPoleTableTest
using Test
include("verify.jl")
@testset "an equation root is not necessarily the tracked acoustic root" begin
    header = "case,K,phase_real,phase_imag,omega_real,growth,residual,dielectric_residual,iterations\n"
    row(z) = join(("case", 0.005, real(z), imag(z), 0.005real(z), 0.005imag(z), 0, 0, 3), ',')
    @test length(pole_table(header * row(0.04 - 0.001im))) == 1
    @test_throws "acoustic phase window" pole_table(header * row(203.43065646176973 + 0im))
end
end

module IVInputChecks
using Test
include("load_inputs.jl")

@testset "The primary adapters share a freeze time and measured moments" begin
    driver = Dict(
        "rise" => 1.0,
        "cutoff" => 160.0,
        "fall" => 0.15,
        "amplitude" => 0.41,
        "mirror_ratio" => 1.64,
        "length_m" => 2.0e7,
        "v0_m_s" => 5.5e6,
        "nu_s_inv" => 58.0,
        "emin_kev" => 50.0,
        "emax_kev" => 200.0,
        "number_flux_index" => 4.0,
        "bath_proton_mass_ratio" => 1836.0,
    )
    h = Dict{String,Any}(
        "t" => driver["cutoff"] + driver["fall"],
        "ne" => 1.0,
        "ni" => 1.0,
        "nref" => 10,
        "beam_current" => 0.0,
    )
    for (sp, mean, var) in (("e", 0.2, 1.7), ("i", -0.001, 0.0002))
        h["N"*sp] = 10
        h[sp*"_counts"] = [4, 6]
        h[sp*"_edges"] = [-1.0, 0.0, 1.0]
        h[sp*"_parallel_mean"] = mean
        h[sp*"_parallel_variance"] = var
    end
    raw = Dict("observations" => Dict("case" => h), "driver" => driver, "input_sha256" => Dict())
    data = reconstruct_onset_states(raw, 16)
    state = data.states["case"]
    @test state.t == data.beam.t == h["t"]
    @test TPSOnset.moments(state.electron).mean ≈ 0.2
    @test TPSOnset.moments(state.electron).variance ≈ 1.7
    @test TPSOnset.moments(state.ion).mean ≈ -0.001
    @test TPSOnset.moments(state.ion).variance ≈ 0.0002
    h["t"] = prevfloat(h["t"])
    @test_throws "wrong freeze time" reconstruct_onset_states(raw, 16)
    h["t"] = data.beam.t
    h["e_counts"] = [4, 5]
    @test_throws ArgumentError reconstruct_onset_states(raw, 16)
end
end
