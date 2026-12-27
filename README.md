# Kronos Korridor – Version 4.6

Run freely through the corridor. The openings in the wall shoot small sticky balls that slowly grow into big blobs.
The bigger they get, the stiffer exactly that part of the body becomes that they stick to. Under a heavy load you stumble, fall onto all fours and can only crawl.
At 100 % you are stuck and have a few seconds to tear yourself free by alternating A and D quickly. Every 80 m a green gate removes up to two blobs.

![A runner in the corridor, balls stick to them](images/title.jpg)

**This game is meant to make you feel helpless.** Every ball that hits costs you a bit of freedom: first an arm no longer obeys, then a leg, and in the end you can only watch and tear at it.
The trap is supposed to be stronger than you. Winning means holding out longer than last time.

**How hard that gets is entirely up to you.** Nearly everything can be switched on, off or adjusted, from a relaxed run with a few balls to a room in which nobody lasts long. → [Make it as hard as you like](#make-it-as-hard-as-you-like)

![Breaking free](images/breaking_free.jpg)

### 14 modes and a level editor
![All modes](images/modes.jpg)

### Special balls
![Ball types](images/ball_types.jpg)

### Outfits, shoes, body shape, hair and ball material
Every outfit can be recoloured and given other materials. A selection:

![Outfits](images/outfits.jpg)

The game is in English; German can be chosen under *Settings → Language*.

**Want to add your own outfits, shoes, hairstyles, sounds, modes or a whole new character?** → [docs/EXTENDING.md](docs/EXTENDING.md)

## Start
Python 3.9 or newer:

```bash
pip install -r requirements.txt
python main.py
```

`python setup.py build_apps` builds a finished Windows program (result in the folder `build`).
Settings and best scores are kept in the folder `.kronos_korridor` in your home directory; those of older versions are taken over automatically.

## Controls
| Key | Effect |
|---|---|
| W A S D or arrows | move (relative to the camera) |
| Mouse / mouse wheel | look around / camera distance |
| Shift | sprint |
| Alt | walk |
| Space | jump |
| C or Ctrl | slide |
| Left mouse button or F | shoot or throw (Defence, Hunt, Tag) |
| Hold right mouse button or F | grappling hook (if switched on) |
| A and D alternating | tear yourself free when you are stuck |
| E | in full run: tear soft balls off with your momentum |
| X | emergency discharge, once per round, as soon as it is charged |
| Enter | in The Trap Awakens: skip the awakening |
| R | restart |
| P / Esc | pause (then H: main menu, Q: quit) |
| Tab | in the hunt: move on to the cannon you are aiming at |
| V | first person / third person; in the hunt: show / hide your own barrel |
| G | balls that block the view: see-through / solid |
| F1 | show the frame rate |
| F2 | floor reflection on/off (saves performance) |
| F11 | full screen |
| M | sound on/off |

### Xbox controller
| Button | Effect |
|---|---|
| Left stick | run (tilted slightly: walk) |
| Right stick | look around |
| Hold X or press the left stick | sprint |
| A / B | jump / slide |
| LB and RB alternating | tear off balls, break free; in the hunt: move on to the cannon aimed at |
| RT / LT | shoot (Defence, Hunt, Tag) / grappling hook |
| Y | first person / third person |
| Press the right stick | balls in the way see-through / solid |
| D-pad up and down | camera distance |
| D-pad left / right | tear off in full run (or skip the awakening) / emergency discharge |
| Start | pause; at the end: again |
| Menus | D-pad or left stick selects, left and right move sliders, A confirms, B goes back |

## Modes
| Mode | What it is about |
|---|---|
| Corridor | run as far as you can, follow the green arrows |
| Blackout | the corridor in the dark, with only a flashlight |
| Stealth | searchlights sweep across the dark corridor: whoever moves in the light is fired at |
| Trap Course | lasers, pressure plates, trapdoors: jump, slide, dodge |
| Rescue Mission | run to her, free her with A - D, escort her to the gate |
| Chamber | balls stick to everything: hold out as long as you can |
| The Trap Awakens | silence, then one eye after another opens; every phase brings a new kind of ball |
| Mirror Chamber | balls bounce, reflections everywhere |
| Shrinking Chamber | the walls close in, tearing balls off stops them for a moment |
| Escape Room | switches need balls on your body as weight |
| Tag | you against her: throw balls until one of you is completely stuck; every round she gets better |
| Hunt | you are one of the wall cannons and can move on to others, the computer dodges |
| Defence | shoot down balls and cannons |
| Sandbox | adjust everything freely |

## Make it as hard as you like
Everything is in the menus, no file has to be edited. The game remembers your choice.

![Menus: modes, game rules, ball types, ball material](images/menus.jpg)

### Game Rules
*Main menu → Game Rules*. They apply to all modes; click a button to switch it.

| Switch | What it does | At first |
|---|---|---|
| Chamber balls | dissolve after a while, or stay for good (chambers and sandbox) | dissolve |
| Loose balls | balls that are not stuck to you grow normally or endlessly | normally |
| Giant balls | you stick to them directly, or only through a small ball in between | directly |
| Sticking in the corridor | balls on you also stick to walls, floor and other balls | off |
| Guns | holes in the wall, or swivelling cannons that aim | holes |
| Grappling hook | pull yourself along and tear yourself free: **makes it easier** | off |
| Drones | two drones follow you and shoot | off |
| Slime trails | balls leave slime that slows you down | off |
| Glue traps | whatever touches them gets stuck | off |
| Barrel in the hunt | show your own cannon | visible |
| Barrage | chambers: now and then hole after hole fires in a wave | off |
| Tear off in full run | E throws up to three balls off: **makes it easier** | on |
| Emergency discharge | X blasts soft balls off once per round: **makes it easier** | on |
| Room width / length | size of the chambers: small rooms are harder | 7.2 x 9 m |

### Ball types
*Main menu → Game Rules → Ball types ...*. *Everything on* switches on all types except the tying strand, *Classic* switches all of them off.

| Type | What it does | Choice |
|---|---|---|
| Ice balls | the floor turns slippery where they land | off / active |
| Magnetic balls | attract each other, even from walls and floor | off / active |
| Late fuses | land small, swell up all at once after a few seconds | off / rare / normal / often |
| Mother balls | burst into many small ones when they hit | off / rare / normal / often |
| Decoys | lie still and glow: touch one and all cannons aim at you | off / rare / normal / often |
| Twins | two balls with a tough strand that wraps around you | off / rare / normal / often |
| Hardening | balls on you get harder and harder to tear off | off / slow / normal / fast |
| Merging | balls that touch slowly grow into one | off / active |
| Strand ties arms and legs | the strand of the twins holds your limbs until you tear one of the two balls off | off / active |
| Awakening | The Trap Awakens brings all kinds one after another, or only those chosen here | all kinds / as chosen here |

All types are off at first. *The Trap Awakens* still brings them, unless *Awakening* is set to *as chosen here*; hardening only ever comes if it is switched on.

### Sandbox
*Main menu → Play → Sandbox*: sliders for gravity, fire rate, shot speed, ball size, growth and room size, plus mirror walls.
With *Fully stuck: keep playing* the round never ends. These values apply only to the sandbox.

### Some starting points
| You want it | Try |
|---|---|
| relaxed | *Classic* ball types, grappling hook on, large room |
| hard | twins and late fuses *normal*, hardening *slow*, drones and barrage on |
| hopeless | *Everything on*, set to *often* and *fast*, strand ties arms and legs, chamber balls *stay*, swivelling cannons, small room, discharge and tearing off in full run switched off |

View, language, picture quality, reflections and sound are under *Main menu → Settings*.

## Files
| File | Content |
|---|---|
| `main.py` | start |
| `game.py` | game loop, controls, graphics, display |
| `balls.py` | soft balls: sticking, growing, pushing aside |
| `chamber.py` | bonds between body parts, floor and walls |
| `runner.py` | animation and body shape, collision cones |
| `body_shape.py` | the body sliders of the editor |
| `ragdoll.py` | body physics with Bullet: weight, joints, muscles, balance |
| `outfits.py`, `tailor.py` | cuts and materials of the outfits; sewing them in the background |
| `shoes.py`, `hairstyles.py` | shoes, stockings, hairstyles |
| `menu.py` | main menu, editor, settings |
| `language.py`, `texts_de.py` | switching the language, German texts |
| `shaders.py` | shaders |
| `sounds.py`, `spatial_audio.py`, `reverb.py`, `mouth.py` | generated sounds, 3D sound for headphones, reverb, muffled voice |
| `ball_types.py` | special balls, hardening, merging, barrage, tearing off in full run, emergency discharge |
| `awakening.py`, `pillars.py`, `report.py` | The Trap Awakens, the Pillar Hall, the round report |
| `modes.py` | blackout, escape room, shrinking chamber |
| `traps.py`, `glue_traps.py`, `extras.py` | trap course, glue traps, drones and slime trails |
| `rescue.py`, `hunt.py`, `defence.py`, `wall_mirrors.py`, `photo_mode.py` | the other modes |
| `cannons.py`, `grappling_hook.py`, `gadgets.py` | swivelling cannons, grappling hook, their 3D models |
| `gamepad.py` | Xbox controller |
| `legacy.py` | takes over settings of older versions |
| `data/` | character, movements, corridor, textures, sounds |
| `tools/` | scripts that created `data/` |

## Maps
Every mode can be played in seven surroundings, chosen at the bottom of the mode selection: Corridor, Hangar, Ball Depot, Laboratory, Reactor, Pillar Hall and Tower.
In the Pillar Hall eight pillars stand in the chambers: they stop shots and give cover, but balls stay stuck to them. The corridor and the Shrinking Chamber are too narrow for pillars.
The rules stay the same everywhere. The Mirror Chamber always keeps its own smooth walls.

![Maps](images/maps.jpg)

## Level editor
*Play → Levels*: build a run out of lasers, trapdoors, plates, glue patches, balls, searchlights and checkpoints.
Choose a part on the left, left click places it, right click removes it, W / S or the mouse wheel move along the corridor.
Every level is a small JSON file in `.kronos_korridor/levels` in your home directory: pass the file on to share the level, put others' files there to play them.

## New in 4.6
- **Twins:** The strand can no longer be stretched by its flying balls and no longer slips through arms, legs, pillars or other balls: it sticks to whatever it touches and wraps around it.
- **Last struggle:** Whoever breaks free from being completely stuck is rid of all balls on her and around her, hardened ones too, and has her breath back.
- **Hardening** that is switched off is now off in The Trap Awakens, too.
- New switch **Strand ties arms and legs** (*Game Rules → Ball types*): off at first, then the strand only slows her down.

## New in 4.5
- **Twins:** The strand no longer slips through the body. It sticks wherever it touches her, wraps around arms, legs and body, and the balls swing around on it.

## New in 4.4
- **New mode The Trap Awakens:** first silence, then one eye after another opens. From 0:30 on every phase brings a new kind of ball and ends in a barrage.
- **New map Pillar Hall** with eight pillars as cover, in the hunt for her, too
- **New ball types**, each one off, rare, normal or often (*Game Rules → Ball types*): late fuses, mother balls, decoys and twins with a tough strand; balls can also harden and merge. Everything is off at first, only The Trap Awakens uses all of them.
- **Barrage:** the holes fire one after another like a wave (*Game Rules*).
- **Tear off in full run** (E) and **emergency discharge** (X, charges when you dodge)
- **Round report** at the end of every round

## New in 4.3
- **Hunt:** Aim at another cannon and press **Tab** (controller: LB or RB) to move on to it, so every corner of the arena can be reached. She can tear herself off floor and walls again; in return the last chance has become harder for her. Hits on her no longer shake your picture.
- **Bars when struggling:** red is only the countdown that runs out; in the sandbox with "Fully stuck: keep playing" the lower bar is your stamina and always blue.

## New in 4.2
- **Tag:** The opponent now follows the same rules as you. Balls tie her to floor, walls and to herself, too many of them make her fall, she has to crawl and tear herself free. Balls lying on the floor stick to her, too.
- **No more staggering with free legs:** When a ball only ties an arm to the body or to a thigh, she walks on normally; just the arm is held. Before, one single ball was enough to throw her about.
- **Stumbling** only happens with something on her legs or with a really heavy load.
- **Less load on the computer:** with many balls on the body the processor needs about half the time per picture, the graphics card calculates only what is close to each ball. New setting **Picture** (fine / faster / fastest) for slow graphics cards.
- **Crash fixed** when changing shoes with a strongly changed body shape
- **Socks and stockings** no longer poke through closed shoes.
- **First person:** the body no longer shows through balls right in front of the eyes.
- Files of versions before 4.0 with German names are tidied up in the settings folder; old settings are kept as `old_settings.json`.

## New in 4.1
- New modes **Stealth** and **Tag** (you and a computer opponent throw sticky balls at each other)
- **Level editor** with two example levels
- **Five new maps** for all modes
- A spoken announcement that had slipped into the voices is gone
- **Hunt:** You are now one of the cannons in the wall and look along its barrel (V hides it); every round it is another one. Shots also arrive in very large rooms.
- **Fully stuck:** She no longer trembles when many balls pull at her, and the first-person picture no longer hops.
- **Smoother big balls** close to the camera, less computing time per picture
- **Shrinking chamber:** a short, heavy steel thud instead of the bell
- **Fishnet and nylon look like yarn, not like latex:** no gloss, larger meshes with round threads, no ring at the ankle

## New in 4.0
- **Everything in English:** program code, file names, texts and guides. German stays available as a language of the game.
- **Guide for extending the game** ([docs/EXTENDING.md](docs/EXTENDING.md)).
- **Real nets:** Fishnet and nylon on shoes and stockings are now truly see-through and show the real skin. The meshes run evenly over leg, ankle and foot.
- **Walking in heels:** The feet no longer tip sideways; heel and ball touch down together, straight and next to each other instead of crossing over.
- **Shoes no longer poke through the balls:** Every one of the 26 models has its own collision shape for toe, platform and shaft.
- **Smoother patent leather:** Highlights on shoes run evenly instead of in small zigzags.
- **Voice:** Only clearly female recordings; everything that had sounded too low is gone, the muffled voice is higher too.
- **Completely stuck:** At 100 % the picture pulses strongly in red, in the sandbox as well, and the last struggle only starts when the display really shows 100 %.
- **Hunt:** Once she sticks to floor or wall, she cannot tear herself away from there any more.

## Earlier versions
- **3.13** nine hairstyles, 26 shoe models, separate stockings, footsteps to match the shoe, more voice
- **3.12** calmer physics, visible magnetic balls, soft landing and getting up
- **3.11** corridor without sticking to the walls, closed neck in first person
- **3.10** hunt, blackout, escape room, shrinking chamber, photo mode, swivelling cannons, grappling hook, controller, glue traps
- **3.0 – 3.9** sandbox, trap course, mirror chamber, rescue mission, defence, body sliders, 3D sound, many outfits
- **2.x** free movement, realistic character, outfit editor, chamber, first person, body physics

## Licence
AGPL-3.0, see [LICENSE](LICENSE). Origin of the individual parts: [LICENSES.md](LICENSES.md).

Unofficial fan project, inspired by the "Kronos Unveiled" trap from *The Incredibles*. Not affiliated with Disney or Pixar.
