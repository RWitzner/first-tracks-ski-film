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

<table>
<tr>
<td width="50%" valign="top">
<img src="docs/gallery/track.webp" width="100%" alt="The deep track he leaves between the trees">

**The run** is physics. Gravity pulls 90 kg of skier downhill, and snow and air slow them. A plan says when to change edge; [the simulation](src/film/ride.py) decides the rest: 172 metres of descent, 57 km/h and 1.1 seconds in the air off the cornice.

</td>
<td width="50%" valign="top">
<img src="docs/gallery/snow.webp" width="100%" alt="Lumps and dust hanging in the air after the last turn">

**The snow in the air** is thrown by the force of each turn and carried by [turbulent air](src/spray/air.py). More than 350,000 parcels of mist, grains and lumps can end up in one picture.

</td>
</tr>
<tr>
<td width="50%" valign="top">
<img src="docs/gallery/mountains.webp" width="100%" alt="The main range above the frozen valley">

**The mountains** begin as an uplifted block. [Rivers and glaciers](src/vista/terrain.py) carve it, snow settles, avalanches clear their paths and forest grows up to the tree line.

</td>
<td width="50%" valign="top">
<img src="docs/gallery/forest.webp" width="100%" alt="A fir with fresh snow on every bough">

**The trees** grow bough by bough and are [snowed on](src/trees/snowfall.py) afterwards. The forest around the run holds 20,473 of them.

</td>
</tr>
<tr>
<td width="50%" valign="top">
<img src="docs/gallery/jacket.webp" width="100%" alt="An orange sleeve, a glove and a pole over untouched snow">

**The jacket** is [simulated cloth](src/gear/cloth.py). Wind presses on the sleeves, and they fold over the moving arms through all 1,200 pictures.

</td>
<td width="50%" valign="top">
<img src="docs/gallery/sound.webp" width="100%" alt="The soundtrack as a picture: every turn glows, the two landings, the slash and the breathing are marked">

**The sound** has no samples. [The synthesiser](src/audio/synth.py) turns speed, edge pressure and the distance to every tree into what you hear under a helmet.

</td>
</tr>
</table>

## Render it yourself

You need [Blender 5.3](https://www.blender.org/download/), Python 3.9 or newer and about 7 GB of
free disk space. A graphics card that Cycles supports makes it bearable.

```sh
git clone --depth 1 https://github.com/RWitzner/first-tracks-ski-film.git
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
python first_tracks.py sound        # out/audio.wav, a few minutes
python first_tracks.py film         # every picture, then out/first-tracks.mp4
```

One picture takes 40 to 70 seconds on an NVIDIA GB10. You can stop the film and start it again,
or share it between machines with `--frames 0-599`. For a quick look, use
`--width 960 --samples 32`.

<details>
<summary><strong>Change the run, the snow or the mountains</strong></summary>

The scene pack saves you the simulations. Each part below can be made again from its code, and
all of them together take about 40 minutes on the GB10:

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

- `sound` and `bake` with `run`, `track`, `sun` and `mountains` give the film's own data back.
  `sleeves` and `trousers` give the same clothes with other folds. `snow` gives the same bursts
  with nearly the same number of parcels, but not each parcel in the same place.
- `still` gives the film's picture. In the first seven and the last eight seconds the gloves and the
  folds in the sleeves differ slightly, because the film uses an earlier bake of them there.
- The film adds small knocks to the camera after rendering
  ([`tools/jolt.py`](tools/jolt.py)). `film` does that too, `still` does not.
- The forest, the rocks and the trees were built in several passes, with later
  passes correcting earlier ones. Their code is all here, in `src/trees`, `src/rocks` and
  `tools`, but no single command replays that history. Use the scene pack for them.
- Tested from a clean copy of this repository: everything on Linux with an NVIDIA GB10, and
  `setup`, `scene` and `sound` on Windows. Rendering on Windows, macOS and graphics cards from
  AMD, Intel and Apple are untested.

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
