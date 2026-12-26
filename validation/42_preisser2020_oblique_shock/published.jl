# Published runs of Preisser et al. (2020), "Influence of He++ and shock geometry on interplanetary
# shocks in the solar wind: 2D hybrid simulations", for the inflow field at 65 degrees to the shock
# normal. The data (doi:10.5281/zenodo.3697360) are licensed under CC-BY-4.0.
using Downloads, HDF5, SHA

const _PREISSER_URL = "https://zenodo.org/api/records/3697360/files"
# SHA-256 of files whose MD5 sums agree with the record.
const _PREISSER_FILES = (
    Fig1_65deg_1perc_Bavg_y = "e23bf5829302cf6bc89971e61cf4789b71e1cd7d86e408f285177100ee0daca9",
    Fig1_65deg_10perc_Bavg_y = "c10dc6fa057caf6d8aebb5edd83ffd3ac504351d66fc909101308649c4f6e944",
    Fig7_65deg_1perc_na_np = "34ec1bcaaa270873a97b0a221a04f42f2f33447a1b372ca29109ed353e9cb976",
    Fig7_65deg_10perc_na_np = "1a77fee8178f6e0494f098c2ec5a374b90e3efd5f93f577e112dc6c044fd41b0",
)
# Figure 6 contains the two-dimensional magnetic magnitude at the same
# instant as Figure 7. Only the separate strip comparison needs these maps.
const _PREISSER_FIELD_MAPS = (
    Fig6_65deg_1perc = "5e05470ac5fff7e28b129e40f70f74008ca32f56a7e8c9a285930407058da754",
    Fig6_65deg_10perc = "2de65689be90f3e92a3e9eb25c1d8ec364fe9f08c01687481a8467a02af392df",
)
const _PREISSER_CELL = 0.5 # ion inertial lengths
const _PREISSER_OUTPUT = 2.5 # inverse gyrofrequencies between two rows, from zero
const _PREISSER_ROWS = 100 # Figure 1 includes times 0 through 247.5

# The path of a verified file, which is loaded once.
function _preisser_file(name::Symbol, directory; offline = false)
    sources = haskey(_PREISSER_FIELD_MAPS, name) ? _PREISSER_FIELD_MAPS : _PREISSER_FILES
    path, expected = joinpath(directory, "$name.h5"), sources[name]
    check(file) =
        bytes2hex(open(sha256, file)) == expected ||
        error("$file does not have the SHA-256 $expected of the published file")
    if !isfile(path)
        offline && error("missing published file in offline mode: $path")
        mkpath(directory)
        # Transfers from Zenodo can stall, so a broken one starts again after a pause.
        broken(_, problem) = problem isa Downloads.RequestError
        load() = Downloads.download("$_PREISSER_URL/$name.h5/content"; timeout = 600)
        partial = retry(load; delays = (10, 30, 60, 120), check = broken)()
        check(partial)
        mv(partial, path)
    end
    check(path)
    return path
end

function _preisser_row(time)
    0 <= time <= (_PREISSER_ROWS - 1) * _PREISSER_OUTPUT ||
        error("no published profile at the time $time")
    row = round(Int, time / _PREISSER_OUTPUT) + 1
    (row - 1) * _PREISSER_OUTPUT == time || error("no published profile at the time $time")
    return row
end

# Keep the y rows for the comparison of transverse sampling widths. The
# published wall is at the largest x. Here it is at zero.
function _preisser_maps(percent, directory; offline = false)
    name = "65deg_$(percent)perc"
    series = "Fig1_$(name)_Bavg_y"
    B = h5read(_preisser_file(Symbol(series), directory; offline), series)
    densities = _preisser_file(Symbol("Fig7_$(name)_na_np"), directory; offline)
    size(B) == (1000, _PREISSER_ROWS) || error("$series has the size $(size(B))")
    x = ((1:1000) .- 0.5) .* _PREISSER_CELL
    protons, helium = map(("np", "na")) do ion
        map2d = h5read(densities, "$(name)_$(ion)_box")
        size(map2d) == (1000, 800) || error("$name $ion has the size $(size(map2d))")
        reverse!(map2d; dims = 1)
    end
    # The figure shows the field and the densities at the time 157.5 for 1% and 160 for 10%.
    late = percent == 1 ? 157.5 : 160.0
    return (; x, B = reverse!(B; dims = 1), protons, helium, late)
end

_preisser_snapshot((; x, B), time) = (; time, x, B = B[:, _preisser_row(time)])

# The mean of |B| over y at the given times, and that of both ion densities at one later time.
function _preisser_shock(percent, times, directory)
    maps = _preisser_maps(percent, directory)
    history = [_preisser_snapshot(maps, time) for time in times]
    average(a) = vec(sum(a; dims = 2)) ./ size(a, 2)
    protons, helium = average(maps.protons), average(maps.helium)
    return (; history, late = (; _preisser_snapshot(maps, maps.late)..., protons, helium))
end
