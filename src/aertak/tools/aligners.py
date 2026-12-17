"""The photo aligners: from the photos' GPS and angles, or from the matches alone."""
from aertak import sky
from aertak.tools.base import ALIGN, Setting, Tool

SETTINGS = (
    Setting("image_size", "Training photo size", 1600, minimum=800, maximum=6000, advanced=True,
            about="Longest side, in pixels, of the photos the model trains on."),
    Setting("video_stride", "Use every Nth video frame", 2, minimum=1, maximum=50, advanced=True),
    Setting("clips", "Sequential matching by clip", False, advanced=True,
            about="For video frames without GPS or capture time, from several clips in one folder: "
                  "match each frame with the next ones of its own clip, read from the file names (the "
                  "longest number is the frame, the rest names the clip: out_0012 (2).png is frame 12 "
                  "of out_# (2)). Off: the photos are matched in file-name order. Turn it on only when "
                  "the names follow such a pattern."),
    Setting("panoramas", "360° panoramas", "auto", choices=("auto", "all", "never"), advanced=True,
            names=("Recognize them", "Every 2:1 photo", "None"),
            about="Photos from 360° cameras, stitched to one picture twice as wide as high "
                  "(equirectangular), are recognized by what their file says, or by their edges "
                  "continuing each other. Choose Every 2:1 photo if yours are not recognized."),
    Setting("hide_below", "Hide below a 360° camera (degrees)", 0, minimum=0, maximum=60, advanced=True,
            about="Only for 360° panoramas: how much around straight down is not used, in degrees from "
                  "the vertical, to leave out the person, pole or drone that carries the camera. 0 uses "
                  "everything; 30 hides a person holding it overhead. What no other photo shows "
                  "from the side stays empty in the model."),
    sky.SETTING,
    Setting("cg_precision", "Large-survey solver precision", 1, minimum=1, maximum=3, advanced=True, slider=True,
            names=("Fast", "Balanced", "Precise"),
            about="Only for surveys too large to adjust in one exact solve (thousands of photos, or "
                  "little GPU memory), which then solve iteratively. 1 (Fast) "
                  "stops early: quickest, but a few weakly linked photos can be left metres off. "
                  "3 solves more fully: about 1.5x the adjustment time, every photo where an exact "
                  "solve puts it. 2 is in between. Smaller surveys are solved exactly either way."),
)


def _run(name: str):
    def run(job) -> None:
        from aertak.work.alignment import align
        align(job, name)
    return run


TOOLS = (
    Tool(name="gps", title="GPS-guided alignment", step=ALIGN, run=_run("gps"), settings=SETTINGS,
         about="Fastest: starts from the photos' GPS and camera angles and adjusts them on the GPU.",
         licence="MIT (Keystone), BSD-3-Clause (COLMAP). " + sky.LICENCE, gpu_gb=lambda facts: 8.0),
    Tool(name="global", title="Alignment from the matches", step=ALIGN, run=_run("global"), settings=SETTINGS,
         about="For photos that do not record the camera's angles: starts from the matches and GPS.",
         licence="MIT (Keystone), BSD-3-Clause (COLMAP). " + sky.LICENCE, gpu_gb=lambda facts: 8.0),
)
