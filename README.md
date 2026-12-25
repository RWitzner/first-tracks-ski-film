<a href="https://rwitzner.github.io/first-tracks-ski-film/"><img src="docs/gallery/first-tracks.webp" width="100%" alt="First Tracks. A film in Python. Watch the film."></a>

<p align="center">
  <a href="https://rwitzner.github.io/first-tracks-ski-film/"><strong>Watch the film</strong></a> ·
  <a href="https://github.com/RWitzner/first-tracks-ski-film/releases/download/v1.0.0/First-Tracks.mp4">Download (40s)</a> ·
  <a href="#how-a-picture-is-made">How it works</a> ·
  <a href="#render-it-yourself">Setup</a>
</p>

**First Tracks** is forty seconds behind the goggles of a freeride skier: a cornice,
a drop, twenty turns and a line through the trees. No camera was there. Every tree,
snowflake and breath is computed by the 22,000 lines of Python in this repository and
rendered in Blender.

<p align="center">
  <a href="https://rwitzner.github.io/first-tracks-ski-film/#3"><img width="32%" src="docs/gallery/drop.webp" alt="The drop from the cornice, seen from the skier's eyes"></a>
  <a href="https://rwitzner.github.io/first-tracks-ski-film/#10"><img width="32%" src="docs/gallery/turn.webp" alt="A powder turn that throws snow over the right hand"></a>
  <a href="https://rwitzner.github.io/first-tracks-ski-film/#18"><img width="32%" src="docs/gallery/trees.webp" alt="Between snow-laden firs"></a>
</p>
<p align="center"><em>Choose a clip to start the film there.</em></p>

There are no photographs, scans, stock models, recordings or AI-generated images in the
film. It starts from an empty scene and a random seed.

## The film

<a href="https://rwitzner.github.io/first-tracks-ski-film/"><img src="docs/gallery/film.webp" width="100%" alt="Fifteen pictures from the film, from the ridge to the last turn"></a>

<p align="center">
  <a href="https://github.com/RWitzner/first-tracks-ski-film/releases/download/v1.0.0/First-Tracks.mp4">1080p film</a> ·
  <a href="https://github.com/RWitzner/first-tracks-ski-film/releases/download/v1.0.0/First-Tracks-Master.mp4">Master (274 MB)</a> ·
  <a href="https://github.com/RWitzner/first-tracks-ski-film/releases/download/v1.0.0/First-Tracks-Soundtrack.wav">Soundtrack</a>
</p>

Wear headphones. The wind, the skis, the breathing and the snow that falls from the
branches are synthesised from the same run that moves the camera.

## How a picture is made

<img src="docs/gallery/layers.webp" width="100%" alt="One picture split into distance, sunlight, skylight, air and lens, and snow in the air">

Blender's Cycles renders only what light does to solid things: sunlight, skylight and
distance. [The compositor](src/film/comp.py) does the rest in Python. It puts haze in the
valley and snow in the air, then sends the light through a small action camera with its own
lens, exposure, sharpening and grain.

**The skier** is a body of 90 kg that gravity pulls and snow slows down. A plan says when to
change edge, and [the physics](src/film/ride.py) decides the rest: 172 metres of descent,
57 km/h, 1.1 seconds in the air off the cornice. Head, arms, poles and skis follow at 240 steps a
second.

**The snow in the air** is thrown by the force of each turn. [The simulation](src/spray/sim.py)
moves it through a box of turbulent air, and more than 350,000 parcels of mist, grains and lumps
can end up in one picture.

**The mountains** begin as an uplifted block. [Rivers and glaciers](src/vista/terrain.py)
carve it, then snow settles, avalanches clear their paths and forest grows up to the
tree line.

**The trees** grow bough by bough and are [snowed on](src/trees/snowfall.py) afterwards. The
near forest holds 20,473 of them.

**The jacket** is cloth. [The sleeves](src/gear/cloth.py) are simulated over the moving arms
for all 1,200 pictures.

**The sound** has no samples. [The synthesiser](src/audio/synth.py) turns speed, edge pressure
and the distance to every tree into six stems, heard from under a helmet.

## Render it yourself

You need [Blender 5.3](https://www.blender.org/download/), Python 3.9 or newer and about 7 GB of
free disk space. A graphics card that Cycles supports makes it bearable.

```sh
git clone https://github.com/RWitzner/first-tracks-ski-film.git
cd first-tracks-ski-film
python first_tracks.py setup        # numba, scipy and OpenCV for Blender's own Python
python first_tracks.py scene        # the baked scene, a 2.9 GB download
python first_tracks.py still 350    # one finished picture, out/stills/c0350.png
```

Try another moment: the film has the pictures 0 to 1199, thirty for each second. If Blender is
not found, set `BLENDER` to its program file.

The soundtrack needs no graphics card, and the whole film needs patience and
[ffmpeg](https://ffmpeg.org/):

```sh
python first_tracks.py sound        # out/audio.wav, a minute or two
python first_tracks.py film         # every picture, then out/first-tracks.mp4
```

One picture takes 40 to 70 seconds on an NVIDIA GB10. You can stop the film and start it again,
or share it between machines with `--frames 0-599`. For a quick look, use
`--width 960 --samples 32`.

<details>
<summary><strong>Change the run, the snow or the mountains</strong></summary>

The scene pack saves you hours of simulation. Each part can be made again from its code:

| Command | Makes | Start reading |
| --- | --- | --- |
| `python first_tracks.py bake run` | The skier's line, body, head, arms and skis | [`src/film/ride.py`](src/film/ride.py) |
| `python first_tracks.py bake track` | The track in the snow | [`src/film/track.py`](src/film/track.py) |
| `python first_tracks.py bake snow` | All snow in the air | [`src/spray/sim.py`](src/spray/sim.py) |
| `python first_tracks.py bake sleeves` | The sleeves of the jacket | [`tools/arms_cloth.py`](tools/arms_cloth.py) |
| `python first_tracks.py bake trousers` | The legs of the trousers | [`tools/gear_cloth.py`](tools/gear_cloth.py) |
| `python first_tracks.py bake mountains` | Ranges, valley and far forest | [`src/vista/terrain.py`](src/vista/terrain.py) |
| `python first_tracks.py bake sun` | Where the sun reaches the ground | [`src/film/sunmap.py`](src/film/sunmap.py) |

If you change the run, bake `track`, `snow`, `sleeves` and `trousers` again, in that order. The
colours, the lens and the grain live in [`src/film/comp.py`](src/film/comp.py) and need no
baking at all.

</details>

<details>
<summary><strong>What the code does and does not reproduce</strong></summary>

- `sound`, `bake run` and `bake track` give the film's own data back, down to rounding.
- `still` gives the film's picture, apart from the folds in the sleeves. The first seven and the last
  eight seconds were rendered with an earlier simulation of the cloth.
- The film adds small knocks to the camera after rendering
  ([`tools/jolt.py`](tools/jolt.py)). `film` does that too, `still` does not.
- The forest, the rocks and the trees were built in several passes over many days, with
  later passes correcting earlier ones. Their code is all here, in `src/trees`, `src/rocks` and
  `tools`, but no single command replays that history. Use the scene pack for them.
- Tested on Linux with an NVIDIA GB10, from a clean copy of this repository. macOS and
  graphics cards from AMD, Intel and Apple are untested.

</details>

<details>
<summary><strong>Find your way around</strong></summary>

| Folder | Holds |
| --- | --- |
| [`src/film`](src/film) | The run, the body, the ground, the renderer's scene and the compositor |
| [`src/spray`](src/spray) | Snow in the air: simulation, light and drawing |
| [`src/vista`](src/vista) | Mountains, valley, far forest and air |
| [`src/trees`](src/trees) | Firs, snags and snow ghosts |
| [`src/rocks`](src/rocks) | Outcrops and the drifts around them |
| [`src/gear`](src/gear) | Gloves, jacket, trousers, skis and poles |
| [`src/audio`](src/audio) | The soundtrack |
| [`src/shared`](src/shared) | Noise, the slope, snow and Blender helpers |
| [`tools`](tools) | Rendering, cloth, corrections and measurements |

Everything is a function of the picture's number, so any picture can be made alone and in any order.

</details>

## License and credits

[MIT](LICENSE), by Robin Witzner. That covers the code, the film, its sound and the scene pack.

The code was written by Claude, directed by Robin Witzner. Footage of real skiing was
watched and measured to learn how fast, how bright and how loud it should be. None of it
is in the film or in this repository.

Built on [Blender](https://www.blender.org/), [NumPy](https://numpy.org/),
[Numba](https://numba.pydata.org/), [SciPy](https://scipy.org/), [OpenCV](https://opencv.org/),
[OpenVDB](https://www.openvdb.org/), [Open Image Denoise](https://www.openimagedenoise.org/) and
[FFmpeg](https://ffmpeg.org/).
