module Reconcile
using HybridPlasmaPIC, Serialization, Test
@testset "Independent cumulative work from exact raw records" begin
    open("work.tsv", "w") do f
        for run in ("frozen", "patched"), species in ("electron", "ion"), i = 1:4
            state = deserialize(joinpath(run * "History", species, "history-$(i).raw"))
            @test state.time == i // 256
            if species == "ion"
                ions = state.ion_rf_phase
                recv = ions.receiver
                mapped, outside, left = ions.total
                before, now = recv.opening_work, recv.last_work
                ideal = before.ideal + now.ideal
                stored = before.stored + now.stored
                pending = sum(recv.pending)
            else
                mapped, outside, left = state.rf_feedback.total
                ideal = stored = mapped
                pending = zero(ideal)
            end
            @test ideal + pending == mapped
            @test mapped + outside + left == 2i
            println(
                f,
                join(
                    (run, species, 32i, ideal, stored, pending, outside, left, stored - ideal),
                    "\t",
                ),
            )
            println((;
                run,
                species,
                step = 32i,
                stored = Float64(stored),
                storage_residual = Float64(stored - ideal),
            ))
        end
    end
end
end
