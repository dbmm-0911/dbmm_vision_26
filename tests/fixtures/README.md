`oblique_strips.png` is an unmodified RGB frame from the local Bevy RoboMaster
validation scene, recorded during the long translation experiment:
`build/p4-live/translation-v4`, sequence 2800, timestamp 1797433177751511964.
Both visible armor plates have a thin outer light strip split by rasterization.
The regression expects two local light pairs; the two thicker inner strips
belong to different plates and must not be paired together.
