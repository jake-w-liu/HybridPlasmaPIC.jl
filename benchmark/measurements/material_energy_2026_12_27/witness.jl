using HybridPlasmaPIC, Test, Serialization
const H = HybridPlasmaPIC
const Q = Rational{BigInt}
println("Julia ", VERSION, " on ", Sys.CPU_NAME, ", Julia threads ", Threads.nthreads())
function model(T, start, coefficient; birth = true)
    v = T(2^-29)
    vt = T(nextfloat(0.75, 10))
    p = ParticleSet{2,T}(1; q = 0, m = 1)
    p.x[1][1] = T(start) * v / 16
    p.x[2][1] = T(1.0)
    p.v[1][1], p.v[2][1] = -v, vt
    p.weight[1] = 1
    b = (
        step = 1,
        population = 1,
        axis = 2,
        side = -1,
        position = (T(1.0), T(0.0)),
        velocity = (T(0), T(0.75), T(0)),
        weight = T(0.5),
        id = UInt64(22),
        tag = UInt32(77),
    )
    walls = (((law = :restitution, coefficient = coefficient), :specular), (:specular, :specular))
    return MaterialYeePIC(
        YeeGrid((4, 4), (T(2), T(2))),
        p;
        dt = T(0.125),
        relativistic = true,
        wall_laws = walls,
        births = birth ? (b,) : (),
    )
end
function check(mode, directory)
    @testset "Material $mode" begin
        for T in (Float64, Float32), b in (true, false), group in (1, 2), coef in (0.0, 0.5, 1.0)
            fresh() = model(T, 3, coef; birth = b)
            src = fresh()
            step!(src)
            step!(src; substeps = group)
            d = material_yee_diagnostics(src)
            event = only(d.events)
            truth(v) = inv(sqrt(big(1.0) - sum(abs2, BigFloat.(v)))) - 1
            reference = truth(event.incoming) - truth(event.outgoing)
            if mode === :write && T == Float64 && coef < 1
                @test event.energy < 0 < reference
                !b &&
                    group == 1 &&
                    println((;
                        coefficient = coef,
                        legacy = Float64(event.energy),
                        reference = Float64(reference),
                    ))
            end
            raw = joinpath(directory, "oldmat$(T)_$(coef)_$(b)_$(group)")
            arc = raw * "_arc"
            if mode === :write
                save_checkpoint(raw, src)
                archive_run(arc, src)
                @test deserialize(raw).configuration.policy === :pec_whitney_boris_contacts_v3
            else
                @test event.energy >= 0
                T === Float64 &&
                    !b &&
                    group == 1 &&
                    println((;
                        coefficient = coef,
                        corrected = Float64(event.energy),
                        reference = Float64(reference),
                    ))
                @test abs(BigFloat(event.energy) - reference) <= big(2.0)^-116
                for (read!, file) in ((load_checkpoint!, raw), (load_archive!, arc))
                    dst = read!(fresh(), file)
                    @test isequal(material_yee_diagnostics(dst), d)
                    @test isequal(
                        material_yee_diagnostics(step!(dst)),
                        material_yee_diagnostics(step!(deepcopy(src))),
                    )
                    save_checkpoint(raw * "_update", dst)
                    @test deserialize(raw * "_update").configuration.policy ===
                          :pec_whitney_boris_contacts_v4
                end
                for ranks in (1, 2, 4), rank = 0:ranks-1
                    frame, receipt = H._mym_partition(fresh(), deserialize(raw), rank, ranks)
                    @test frame.totals == d.material
                    @test receipt.events == d.events
                    @test receipt.work == d.work
                end
            end
        end
    end
end
