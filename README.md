# DiabloClone GPU Prototype

An independent Python action-RPG prototype with procedural terrain, a GPU
renderer, streamed world chunks, navigation, combat, and generated visual
assets. This is a fan-made prototype and is not affiliated with or endorsed
by Blizzard Entertainment.

## Requirements

- Python 3.10 or later
- A graphics driver supporting OpenGL 3.3 or later

Install the Python dependencies:

```bash
python -m pip install pyglet moderngl numpy
```

## Run

From the `game` directory:

```bash
python DiabloClone_GPU_0.10.4.py
```

The script expects the `assets` and `settings` directories alongside it.
The supplied debug configuration is in `game/settings/diabloclone_debug.json`.
Save games are created under `game/save/`.

## Assets

The default `game/assets` folder contains the original generated assets
provided with the prototype. Their `SOURCES.txt` files document their origin.
An optional, slightly darker color-graded variant is available as
`assets_dark_fantasy.zip`; extract its `assets/` folder and replace
`game/assets/` to try it. Keep a backup if you want to switch back.

The visuals are original generated assets and are not Diablo II game assets.
The optional variant preserves the source image dimensions and alpha channels.

## Notes

- The uploaded project version is `0.10.4`; the later local `0.10.5` file was
  not part of the files supplied for this repository.
- `hero_directions.png` is included in the character assets but is not loaded
  by the current script; the renderer uses `hero_walk_8x4.png`.
