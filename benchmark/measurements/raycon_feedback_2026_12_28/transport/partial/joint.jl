function refined_history(n)
    epower = 8192
    ipower = 512
    st = simulation(Float64, true, :resolved; launch_e = epower, launch_i = ipower)
    opening = deepcopy(st.beta)
    clock = @timed for _ = 1:n
        step!(st, st.owners, 2HSTEP / n)
    end
    d = toroidal_annulus_diagnostics(st)
    @test !same(opening, d.beta) && iszero(d.accounting_defect)
    e = d.rf_heating
    i = d.ion_rf_heating
    @test e.cumulative_launch_energy ==
          Q(3 // 2) * Q(HSTEP) * epower ==
          e.cumulative_work +
          e.cumulative_outside_absorbed_energy +
          e.cumulative_unabsorbed_residual
    @test i.cumulative_debit ==
          Q(3 // 2) * Q(HSTEP) * ipower ==
          sum(r -> sum(r.cumulative_absorption), i.receivers) +
          i.cumulative_other_species_absorption +
          i.cumulative_unallocated_launch
    for r in i.receivers
        @test r.cumulative_absorption.mapped == r.total_pending + r.cumulative_work.ideal
        @test r.cumulative_work.stored > 0
    end
    he, dt = map(r -> Float64(sum(r.cumulative_absorption)), i.receivers)
    electron = Float64(e.cumulative_work + e.cumulative_outside_absorbed_energy)
    hevel = vcat(st.owners[2].v...)
    dvel = vcat(st.owners[1].v...)
    mapped = map(r -> Float64(r.cumulative_absorption.mapped), i.receivers)
    stored = map(r -> Float64(r.cumulative_work.stored), i.receivers)
    pending = map(r -> Float64(r.total_pending), i.receivers)
    println((;
        n,
        he,
        dt,
        electron,
        mapped,
        stored,
        pending,
        clock.time,
        clock.bytes,
        rss = Sys.maxrss(),
    ))
    flush(stdout)
    return (; he, dt, electron, hevel, dvel, pressure = copy(d.fields.pe))
end
@testset "Additional coupled time study" begin
    runs = map(refined_history, (2, 4, 8, 16))
    for field in (:he, :dt, :hevel, :dvel, :pressure, :electron)
        x = map(r -> getproperty(r, field), runs)
        diff = ntuple(i -> norm(x[i+1] - x[i]), 3)
        rate = log2(diff[1] / diff[3]) / 2
        println((; field, diff, rate))
        @test diff[1] > diff[2] > diff[3] > 0
        @test 0.7 <= rate <= 1.3
    end
end
