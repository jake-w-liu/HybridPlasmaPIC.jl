function runprimary(tag, powers)
    open(joinpath(@__DIR__, tag * "-$RANK.log"), "w") do file
        for p in powers, T in (Float32, Float64), d = 1:3, sh = 0:2
            compare(file, T, NR == 1, d, sh, p, reference(; power = p))
        end
    end
end
function runextra(tag, powers)
    open(joinpath(@__DIR__, tag * "-$RANK.log"), "w") do file
        for p in powers, T in (Float32, Float64), d = 1:3, sh = 0:2, forcing in (false, true)
            n = ntuple(k -> k == d ? 3 : 5, 3)
            compare(
                file,
                T,
                NR == 1,
                d,
                sh,
                p,
                reference(; power = p);
                n,
                component_forcing = forcing,
                max_jv_shrink = 0,
            )
        end
    end
end
