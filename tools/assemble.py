"""Frames + sound -> the film. assemble.py <frames dir> <out.mp4> [crf=14] [audio=out/audio.wav] [peak=50]: at most that many Mbit/s, so phones and TVs play it (level 4.1)"""
import os, subprocess, sys
a = sys.argv[1:]; o = dict(crf="14", audio="out/audio.wav", preset="slow", peak=""); o.update(dict(k.split("=", 1) for k in a[2:]))
miss = [f for f in range(1200) if not os.path.exists(f"{a[0]}/c{f:04d}.png")]
if miss: sys.exit(f"{len(miss)} frames are missing, first {miss[:10]}")
v = "scale=in_range=full:out_range=tv:out_color_matrix=bt709:flags=lanczos+accurate_rnd,format=yuv420p,setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709"
low = ["-maxrate", o["peak"] + "M", "-bufsize", o["peak"] + "M", "-level", "4.1", "-refs", "4"] if o["peak"] else []
r = subprocess.call(["ffmpeg", "-hide_banner", "-loglevel", "warning", "-stats", "-y", "-framerate", "30", "-i", f"{a[0]}/c%04d.png", "-i", o["audio"], "-vf", v, "-c:v", "libx264", "-preset", o["preset"],
                     "-crf", o["crf"], *low, "-profile:v", "high", "-x264-params", "aq-mode=3:aq-strength=0.9:deblock=-1,-1", "-color_range", "tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                     "-c:a", "aac", "-b:a", "320k", "-ar", "48000", "-shortest", "-movflags", "+faststart", a[1]])
sys.exit(r)
