"""How much of the view is hidden by snow in the air, picture by picture: a block of the picture counts as hidden when it is bright, colourless and
without detail.
  python tools/veil.py <film.mp4 | folder of pictures> [out.json]"""
import json, subprocess, sys
import numpy as np
W, H, B = 256, 144, 16


def stat(f):
    f = f.astype(np.float32); Y = f @ np.array([.299, .587, .114], np.float32); S = f.max(-1) - f.min(-1)
    b = lambda a: a.reshape(H // B, B, W // B, B).transpose(0, 2, 1, 3).reshape(H // B, W // B, -1)          # noqa: E731
    y, s = b(Y), b(S); sd = y.std(-1); m = y.mean(-1); hid = (sd < 7.0) & (m > 120) & (s.mean(-1) < 46)
    up = hid[:6]                                                    # the upper two thirds: where he looks
    return float(hid.mean()), float(up.mean()), float(Y.mean()), float(sd.mean())


if __name__ == "__main__":
    src = sys.argv[1]; inp = ["-i", src] if src.endswith(".mp4") else ["-framerate", "30", "-i", src + "/c%04d.png"]
    p = subprocess.Popen(["ffmpeg", "-v", "error", *inp, "-vf", f"scale={W}:{H}:flags=area", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"], stdout=subprocess.PIPE); R = []
    while True:
        d = p.stdout.read(W * H * 3)
        if len(d) < W * H * 3:
            break
        R.append(stat(np.frombuffer(d, np.uint8).reshape(H, W, 3)))
    R = np.array(R); up = R[:, 1]; print(len(R), "pictures")
    for lim in (.5, .7, .9):
        on = up > lim; e = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0])); runs = [(a, b) for a, b in e.reshape(-1, 2) if b - a >= 2]
        print(f"upper part hidden > {lim:.0%}:", ", ".join(f"{a / 30:.2f}-{b / 30:.2f} ({(b - a) / 30:.2f} s)" for a, b in runs) or "never")
    if len(sys.argv) > 2:
        json.dump(R.round(4).tolist(), open(sys.argv[2], "w"))
