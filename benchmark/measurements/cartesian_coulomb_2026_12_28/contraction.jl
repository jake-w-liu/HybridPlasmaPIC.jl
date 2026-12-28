# Run in the c3713548 project with arguments for the d37f5607 tree,
# the c3713548 tree and the parent directory of the two writer outputs.
using CUDA, HybridPlasmaPIC, Serialization
CUDA.allowscalar(false)
const E = Base.get_extension(HybridPlasmaPIC, :HybridPlasmaPICCUDAExt)
const src = "ext/cuda_electrostatic/coulomb.jl"
const old = read(joinpath(ARGS[1], src), String)
const cur = read(joinpath(ARGS[2], src), String)
part(s) = s[first(findfirst("@inline function _ces_coulomb_rotation(", s)):first(
    findfirst("function _ces_coulomb_transfer!", s),
)-1]
const o = part(old)
const c = part(cur)
const u = c[first(findfirst("        # Zero is valid", c)):first(findfirst("        newa =", c))-1]
const now =
    replace(c, r"# The rotation uses binary64.+?(?=@inline function _ces_coulomb_pair!)"s => "")
const v = "(longitudinal * direction[d] + polar * perpendicular[d]) + azim * tangent[d]"
const defs = Dict(
    :old => o,
    :oldguard => replace(o, "        newa =" => u * "        newa ="),
    :newguard => now,
    :newplain => replace(now, u => ""),
    :first => replace(
        now,
        v => "fma(azim,tangent[d],fma(longitudinal,direction[d],CUDA.mul_rn(polar,perpendicular[d])))",
    ),
    :second => replace(
        now,
        v => "fma(azim,tangent[d],fma(polar,perpendicular[d],CUDA.mul_rn(longitudinal,direction[d])))",
    ),
    :separate => replace(
        now,
        v => "CUDA.add_rn(CUDA.add_rn(CUDA.mul_rn(longitudinal,direction[d]),CUDA.mul_rn(polar,perpendicular[d])),CUDA.mul_rn(azim,tangent[d]))",
    ),
)
for (k, code) in defs
    Base.include_string(
        E,
        replace(
            code,
            ("_ces_coulomb_pair!" => "_testpair_$(k)!"),
            ("_ces_coulomb_scatter!" => "_testscatter_$(k)!"),
            ("_ces_coulomb_rotation" => "_testrotation_$(k)"),
        ),
    )
end
function test(s, kernel)
    ps = only(s.species)
    n = length(ps.id)
    cfg = s.configuration.coulomb
    cells = only(s.configuration.n)
    channel = UInt32(65537)
    epoch = UInt64(0)
    step = UInt32(s.step)
    w = E._ces_coulomb_motion(cfg, 1, n, cells)
    st = (; status = CUDA.zeros(Int64, 3), stream = CUDA.stream())
    shuffle = E._CH._counter_cell_key(cfg.seed, E._CES_COULOMB_SHUFFLE, epoch)
    scatter = E._CH._counter_cell_key(cfg.seed, E._CES_COULOMB_SCATTER, epoch)
    weight_key = E._ces_weight_key(cfg, epoch, channel)
    E._ch_launch!(st, "keys", E._ces_coulomb_keys!, n, w.keys, CUDA.CuArray(only(ps.x)), 1.0, cells)
    sort!(w.keys)
    E._ch_launch!(st, "offsets", E._ces_coulomb_offsets!, cells + 1, w.offsets, w.keys, n)
    fill!(w.receipt, Int64(0))
    E._ch_launch!(
        st,
        "shuf",
        E._ces_coulomb_shuffle!,
        cells,
        w.keys,
        w.offsets,
        w.receipt,
        shuffle,
        channel,
        step,
    )
    foreach(copyto!, w.after, only(s.coulomb_source.before))
    E._ch_launch!(
        st,
        "scatter",
        kernel,
        n,
        w.after,
        CUDA.CuArray(ps.weight),
        weight_key,
        w.keys,
        w.offsets,
        cfg.gcdt[1],
        cfg.u_floor,
        scatter,
        channel,
        step,
    )
    diff = vcat(map(-, ps.v, map(Array, w.after))...)
    return count(!iszero, diff), maximum(abs, diff)
end
for origin in ["cx104parent", "cx104data641"], n in [64, 4096]
    s = deserialize(joinpath(ARGS[3], origin, "legacy-Float64-$(n)-16.state"))
    println((; origin, n))
    @show test(s, E._ces_coulomb_scatter!)
    for k in sort(collect(keys(defs)))
        println(k, " ", test(s, getfield(E, Symbol("_testscatter_", k, "!"))))
    end
    flush(stdout)
end
