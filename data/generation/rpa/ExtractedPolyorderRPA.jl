# Bundle standalone random-phase approximation routines and spinodal root finding.
module ExtractedPolyorderRPA
include("upstream/src/rpa.jl")
include("stability_limit.jl")
end
