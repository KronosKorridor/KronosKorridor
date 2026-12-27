# Extending the game

Everything is plain Python with [Panda3D](https://docs.panda3d.org/) and NumPy. Start the game with `python main.py`; after a change simply start it again.
`python main.py --selftest` starts it briefly, saves `selftest.png` and quits - handy for checking that nothing is broken.

Contents: [How it fits together](#how-it-fits-together) · [Colours and materials](#colours-and-materials) · [Outfits](#a-new-outfit) · [Shoes](#a-new-shoe) ·
[Stockings](#new-stockings) · [Hairstyles](#a-new-hairstyle) · [Player models](#a-new-player-model) · [Movements](#new-movements) · [Sounds](#new-sounds) · [Modes](#a-new-mode) · [Sandbox switches](#new-switches-and-sliders) · [Languages](#a-new-language)

## How it fits together

* **Units:** metres, seconds, kilograms. `x` = right, `y` = forward, `z` = up. The character stands at `(game.x, game.y)`.
* **One frame:** `Game._simulate(dt)` moves everything (input → `runner.Body.animate` → `ragdoll` → `balls`), `Game._draw(dt)` puts camera, bones and balls into the shaders.
* **Rest pose:** all meshes (skin, clothes, shoes, hair) are stored in the same rest pose with the same 24 bones. Every point has up to four bones (`gi`) and weights (`gw`). The graphics card does the bending.
* **Collision:** balls do not touch the mesh but about 40 cones (`runner.py`, `ka`/`ke` = both ends, `kr` = both radii, `kb` = bone). They are fitted to skin, clothes and shoes automatically.
* **`data/` is generated.** The scripts in `tools/` create it. For most extensions you do not need them.

## Colours and materials

Materials are lines in `MATERIAL` (`outfits.py`): `(roughness, metal, clear coat, grain, glow)`.

```python
'Rubber': (0.70, 0, 0.10, 0, 0),
```

That is all: it appears in the editor by itself. A grain below 0 selects a pattern (ribs, jeans, lace, ...), which is drawn in `fabric_tex` in `shaders.py`.
Materials only for shoes and stockings are in `LEG_MATERIALS` (`shoes.py`). Names listed in `SEE_THROUGH` are really transparent.

## A new outfit

An outfit is a *cut* on the body mesh: for every point a distance in metres, `> 0` = fabric, `< 0` = open. That way nothing can poke through.

1. Add an entry at the end of `OUTFITS` in `outfits.py`:

   ```python
   dict(
       name='Sport Set',
       zones=('Top & shorts', None, 'Hem', 'High heels'),     # names in the editor, None = zone not used
       colors=[(0.02, 0.15, 0.40), S, GREY, S],               # linear RGB, one per zone
       materials=['Fabric', 'Fabric', 'Ribbed', 'Leather'],
       shoe='pumps',                                          # optional: model that belongs to it (shoes.py)
   ),
   ```

   Optional keys: `barefoot=True`, `skirt=0.65` (height of a skirt's hem), `stocking=2`, `pants=0.09` (trousers down to this height).

2. Write the cut as a method of `Tailor` and append it to the list in `Tailor.cut` (same position as in `OUTFITS`):

   ```python
   def sport_set(self):
       x, y, z, ax, front_side, torso, sleeveless = self._parts()      # ax = |x|
       top = _and(1.40 - z, z - 1.12, (0.30 - self.arm) * 0.1)         # between 1.12 m and 1.40 m, without sleeves
       shorts = _and(1.00 - z, z - 0.70, (0.35 - self.arm) * 0.1)
       fabric = _or(top, shorts)
       hem = 0.006 - fabric                                            # the last 6 mm before the edge
       return fabric, np.full(len(x), -1.0), hem, np.ones(len(x)), 16  # fabric, zone 2, zone 3, extra, tightness
   ```

   `_and` = minimum (both must hold), `_or` = maximum. `sport_bikini` is a good short example.
3. Increase `VERSION` in `outfits.py`. Otherwise the old, already sewn version from the store is used.

## A new shoe

**Only new colours or materials for an existing model** - one entry in `SHOES` in `shoes.py`, nothing else:

```python
_s('red_pumps', 'Red Pumps', [(0.5, 0.01, 0.02), S, S, SILVER], ['Patent', 'Patent', 'Leather', 'Metallic'], zones=OR, mesh='pumps'),
```

**A new shape:** shoes are formulas over the space around the foot (`tools/shoe_models.py`). Needs `pip install scipy scikit-image bpy`.

```python
@model('my_boot', 'My Boot', 'pointed', platform=0.02)     # pointed, round_toe, peep or is_open: shape of the toe
def my_boot(k):
    g = neckline(k)                                        # edge line: > 0 = covered by the shoe
    k.part(k.sheet(g), 0, edge=g, lining=0.0010)           # zone 0: upper
    k.part(k.sole(), 1)                                    # zone 1: heel & sole
    k.part(k.heel(), 1)
```

```bash
python tools/shoemaker.py my_boot
```

Then add the line to `SHOES` with the same name and the same platform thickness. The collision shape follows by itself. The footstep sound follows too (`platform`, otherwise `heels`; `step='sock'` etc. in the entry chooses another).

## New stockings

One entry in `STOCKINGS` (`shoes.py`): `top` = height of the edge in metres, `waistband` = width of the band, plus title, zones, colours, materials.

## A new hairstyle

Hair from MakeHuman (or its community assets) can be used directly:

1. Put the folder (with `.mhclo`, `.obj`/`.npz` and `_diffuse.png`) into `sources/makehuman/data/hair/`.
2. Add its name to `HAIRSTYLES` in `tools/export_hair.py` and run `python tools/export_hair.py my_hair`.
3. Add `('My Hair', 'my_hair')` to `HAIRSTYLES` in `hairstyles.py`.

The mesh is stored in `data/hair.npz` with the keys `my_hair.v`, `.n`, `.uv`, `.i`, `.w`, `.t` (see the table below), the picture as `data/hair_my_hair.png`. If you write these yourself, you can use hair from any program.

## A new player model

The character consists of `data/character.npz` (meshes and skeleton), `data/body.npz` (fine body mesh for sewing clothes), `data/character.json` (measurements of the suit) and the pictures `skin.png`, `eyes.png`, `brows.png`, `lashes.png`, `hair.png`.

### Simple way: another person made with MakeHuman
`tools/character.py` builds the body from the MakeHuman data. The proportions are set there as weights of morph targets. Change them, then create everything in this order:

```bash
python tools/export_character.py
python tools/export_foot.py
python tools/export_barefoot.py
python tools/export_hair.py
python tools/shoemaker.py
python tools/export_motion.py
```

Needed: `bpy`, Pillow, scipy, scikit-image, the folder `data` of MakeHuman 1.1.1 in `sources/makehuman/data/` (Ubuntu package `makehuman-data`), and for the movements the CMU recordings as BVH in `sources/cmu/data/` (https://github.com/una-dinosauria/cmu-mocap).
Finally increase `VERSION` in `outfits.py` so that all outfits are sewn again on the new body.

### Your own mesh (Blender, VRoid, ...)
Bring the model into the same rest pose (arms hanging slightly away from the body, feet as in the original, about 1.72 m tall, looking along +y) and weight it to these 24 bones:

`root, spine05, spine04, spine03, spine02, spine01, neck, head`, then for `.L` and `.R` each: `clav, uarm, larm, hand, thigh, shin, foot, toe`

`character.npz` contains for every part (`suit`, `skin`, `gloves`, `eyes`, `brows`, `lashes`, `hair`, `foot`, `barefoot`) these arrays:

| Key | Shape | Meaning |
|---|---|---|
| `<part>_v` | (n, 3) | points in metres |
| `<part>_n` | (n, 3) | normals |
| `<part>_uv` | (n, 2) | texture coordinates |
| `<part>_i` | (n, 4) | numbers of the bones |
| `<part>_w` | (n, 4) | weights, sum 1 |
| `<part>_t` | (m, 3) | triangles |
| `heads`, `end` | (24, 3) | start and end of every bone |
| `parents` | (24,) | number of the bone above |

The easiest start is to load the existing file, replace one part and save it again:

```python
import numpy as np
d = dict(np.load('data/character.npz'))
d['hair_v'], d['hair_n'], d['hair_uv'] = my_points, my_normals, my_uv
d['hair_i'], d['hair_w'], d['hair_t'] = my_bones, my_weights, my_triangles
np.savez_compressed('data/character.npz', **d)
```

If the body itself changes, `body.npz` (`v, n, uv, i, w, t`, denser mesh of the skin) must match it, because the clothes are cut from it; the cuts use fixed heights, so stay close to the original proportions or adjust the numbers in `outfits.py`. The collision cones are fitted automatically at the start.

## New movements

`data/motion.npz` holds quaternions `(frames, 24 bones, w x y z)`: loops `walk_q`, `jog_q`, `sprint_q` with `_stride` (metres per loop), `_speed` and `_air` (height above the floor per frame), and the single movements `fall_q`, `rise_q`, `lie_q`, `stumble_q`, `crawl_q`.
`tools/export_motion.py` converts BVH files. Fixed poses (standing, jumping, sliding) are angles at the top of `runner.py`.

## New sounds

Put an `.ogg` into `data/`. The name decides everything: `sound_stick7.ogg` is another variant for `stick`, `voice_short8.ogg` another for `short`. Variants are chosen at random. A new kind is played with

```python
self.play_sound('bang', 0.8, place=np.array([x, y, z]))      # sound_bang1.ogg, sound_bang2.ogg ...
self.voice('effort', 0.6)                                    # a sound of the character, only one at a time
```

Muffled versions of all voices are created by `mouth.py` on the first launch (increase `VERSION` there after replacing recordings). Please only add sounds with a free licence and list them in `LICENSES.md`.

## A new mode

Example: a mode called *Storm*.

1. **Switch:** add `'storm'` to the names in `Game._mode` and write

   ```python
   def start_storm(self):
       self._mode('chamber', 'storm')      # 'chamber' = closed room; leave it out for the corridor
       self.reset()
   ```
2. **Menu:** one line in `MODES` in `menu.py`: `('Storm', 'storm', 'Hold on tight', 'storm', 't'),` - name, `start_...`, description, key and unit of the best score. Add the key to `BEST_KEYS` in `game.py`.
3. **Rules:** put them into a class of their own. `modes.py` shows it with three short examples. The pattern is always the same:

   ```python
   class Storm:
       def __init__(self, game):
           self.s = game

       def reset(self):                # new round
           self.time = 0.0

       def update(self, dt):           # once per step while the game is running
           self.time += dt
           self.s.v[0] += 2.0 * np.sin(self.time) * dt      # wind pushes her
   ```

   Create it in `Game.__init__`, call `reset()` in `Game.reset` and `update(dt)` in `Game._simulate`, each with `if self.storm:`.

Useful things: `game.x, game.y, game.v` (place and speed), `game.burden` (0..1), `game.balls.all_items`, `game.balls.on_body()`, `game.body` (skeleton), `game.info_time` and `game.t_info.setText(...)` (message on the screen).
A ball is fired with `game.balls.all_items.append(Ball(position, speed))`.

## A new map
Maps live in `maps.py`. A map is made of pieces 3 m long, so it works in every mode without further changes:

```python
def cellar_wall(p, variant):          # variant 0-3: small differences between neighbouring pieces
    skirting(p, CYAN)                 # light strip along the floor
    hole(p)                           # mouth of the cannon hole - keep it, the game shoots from there
    panel(p, -1.5, -0.6, 0.16, 3.6)   # wall plate from y = -1.5 to -0.6, 0.16 to 3.6 m high
    panel(p, 0.6, 1.5, 0.16, 3.6)
    if variant == 1:
        p.ball((1.2, 0, 0.5), 0.5)    # x > 0 lies behind the wall

def cellar_roof(p, half, variant):    # covers the room from -half to +half
    p.box((-half, -1.5, 3.7), (half, 1.5, 3.8), WALL)
    p.box((-0.8, -0.1, 3.6), (0.8, 0.1, 3.65), ICE, glow=5.0)

MAPS['cellar'] = ('Cellar', cellar_wall, cellar_roof, 3.55, 1)
```

The surface of the wall is x = 0 and the room lies at x < 0: nothing should stick out further than about 10 cm, bodies and balls do not know about it.
The last two entries of the tuple are the height up to which balls can fly and how many extra pieces are placed behind the corners (needed for open halls).

## A new ball type
The special balls are in `ball_types.py`:

1. Add the name to `KINDS` and a default to `DEFAULTS` (0 = off, 1 to 3 = rare to often).
2. `dress()` prepares a freshly fired ball, `trigger()` and `update()` decide what happens to it, `look()` tells the shader how it glows.
3. Its name for the round report belongs into `NAMES` in `report.py`, its button into `TYPES` in `menu.py`.
4. If The Trap Awakens is to bring it, too, add it to a phase in `awakening.py`.

## Levels as files
A level is a JSON file, see `data/levels/` for examples and the top of `levels.py` for the format. New parts are added in `KINDS` and `Level.build`.

## New switches and sliders

Default values of the sandbox are in `SANDBOX_DEFAULTS` in `menu.py`, all other settings next to it; everything in `game.settings` is saved by itself. Search for an existing switch, for example `pinning`, to see all places it appears in.

## A new language

Texts are written in English in the program. `texts_de.py` is the table for German: `'English text': 'translation'`.

1. Copy it to `texts_fr.py`, name the table `FRENCH` and translate the right-hand sides.
2. Import it in `language.py`, add `('fr', 'Français')` to `LANGUAGES` and choose the table according to the language where `GERMAN` is used.

Texts without a translation stay in English, so you can translate bit by bit. Keep spaces and `\n` as they are.
