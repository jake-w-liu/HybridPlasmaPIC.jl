let src = read(joinpath(@__DIR__, "overlap.jl"), String)
    Base.include_string(@__MODULE__, first(split(src, "function compare(T")), "overlap.jl")
end
let base = read(
        joinpath(ENV["REACTION_PRIOR"], "src", "io", "ionizing_es_product_reuse_checkpoint.jl"),
        String,
    ),
    check = read(joinpath(pwd(), "src", "io", "ionizing_electrostatic_checkpoint.jl"), String)

    src = base[first(findfirst("function _ionizing_es_replay_products(", base)):end]
    src *= check[first(findfirst("function _validate_ionizing_es_checkpoint(", check)):first(
        findfirst("function _ionizing_es_check_elastic_radius(", check),
    )-1]
    src *= check[first(findfirst("function _validate_ionizing_es_source_checkpoint(", check)):first(
        findfirst("function _validate_ionizing_es_ballistic(", check),
    )-1]
    src = replace(
        src,
        "_ionizing_es_replay_products(" => "_before_products(",
        "_validate_ionizing_es_checkpoint(" => "_before_checkpoint(",
        "_validate_ionizing_es_source_checkpoint(" => "_before_source(",
        "function _validate_checkpoint_state(s, st::IonizingElectrostaticPIC)" => "function _before_validate(s, st::IonizingElectrostaticPIC)",
    )
    Core.eval(H, Meta.parseall(src))
end
function bench(T, cas, budget)
    st, ps = setup(T, budget, cas)
    step!(st, ps, 1 / 2)
    for _ = 1:3
        step!(st, ps, 1 / 2)
    end
    s = H._checkpoint_state(st, ps)
    previous = deepcopy(s)
    H._before_validate(s, st)
    H._validate_checkpoint_state(s, st)
    times = zeros(2, 13)
    bytes = zeros(Int, 2, 13)
    for k = 1:13
        for phase in (isodd(k) ? (1, 2) : (2, 1))
            sample = if phase == 1
                @timed H._before_validate(s, st)
            else
                @timed H._validate_checkpoint_state(s, st)
            end
            times[phase, k] = 1e6sample.time
            bytes[phase, k] = sample.bytes
        end
    end
    @test isequal(s, previous)
    med = x -> ntuple(i -> sort(x[i, :])[7], 2)
    μs = med(times)
    allocations = med(bytes)
    ratio = μs[2] / μs[1]
    bytesratio = allocations[2] / allocations[1]
    println((; T, cas, budget, μs, allocations, ratio, bytesratio, peak = Int(Sys.maxrss())))
    println((; times, bytes))
    @test ratio <= 1.5
    @test bytesratio <= 1.5
end
@testset "Validation costs over original and revised reader" begin
    for T in (Float32, Float64),
        cas in (:pair, :corner, :stagger),
        budget in (64, cas === :pair ? 6 : cas === :corner ? 3 : 5)

        bench(T, cas, budget)
    end
end
