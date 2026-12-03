# A failed ledger is not an unresolved physical measurement. Compare the
# status against the actual signed endpoint before deriving any floor or ratio.
function work_resolution(st, work, refwork, extra, sampled_peak)
    peak = st["max_energy_error"]
    difference = st["work_difference"]
    all(isfinite, (peak, difference, work, refwork, extra, sampled_peak)) &&
        0 <= sampled_peak <= peak &&
        st["additional_work"] == extra &&
        difference == work - refwork - extra || error("invalid work-resolution diagnostics")
    floor = max(1e-12, peak, abs(difference))
    return (; floor, resolved = abs(extra) > 100floor)
end
