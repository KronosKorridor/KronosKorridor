"""Settings and scores written by versions before 4.0 used German names. They are read once and written back under
the new names; the old files are kept as old_settings.json and old_scores.json."""

import json
import os

SETTINGS = {  # settings, body shape, ball material, sandbox
    'form': 'shape',
    'po': 'buttocks',
    'brust': 'bust',
    'abstand': 'spacing',
    'fuelle': 'fill',
    'haengen': 'hanging',
    'taille': 'waist',
    'huefte': 'hip',
    'straff': 'firm',
    'schenkel': 'thighs',
    'waden': 'calves',
    'oel': 'oil',
    'durch': 'sheer',
    'kugel': 'ball',
    'farbe': 'color',
    'licht': 'light',
    'glanz': 'gloss',
    'rau': 'roughness',
    'metall': 'metal',
    'transp': 'transparency',
    'schiller': 'iridescence',
    'leuchten': 'glow',
    'muster': 'pattern',
    'fein': 'detail',
    'schuh': 'shoe',
    'strumpf': 'stocking',
    'schuhstil': 'shoe_style',
    'titel': 'title',
    'farben': 'colors',
    'stoffe': 'materials',
    'strumpfstil': 'stocking_style',
    'haut': 'skin',
    'haar': 'hair',
    'frisur': 'hairstyle',
    'stil': 'style',
    'sprache': 'language',
    'breite': 'width',
    'laenge': 'length',
    'maus': 'mouse',
    'laut': 'volume',
    'zischen': 'hissing',
    'hall': 'reverb',
    'ohren': 'ears',
    'aufloesen': 'dissolve',
    'endlos': 'endless',
    'direkt': 'direct',
    'wandkleben': 'stick_to_walls',
    'eis': 'ice',
    'kanonen': 'cannons',
    'haken': 'hook',
    'durchsicht': 'see_through',
    'kleber': 'glue',
    'drohnen': 'drones',
    'schleim': 'slime',
    'sand': 'sandbox',
    'schwer': 'gravity',
    'tempo': 'speed',
    'groesse': 'size',
    'wuchs': 'growth',
    'fixieren': 'pinning',
    'spiegel': 'mirror',
    'kopfhoerer': 'headphones',
    'federn': 'sway',
    'stimme': 'voice',
}
MATERIALS = {
    'Matt': 'Matte',
    'Stoff': 'Fabric',
    'Seide': 'Silk',
    'Leder': 'Leather',
    'Lack': 'Patent',
    'Leuchtend': 'Glowing',
    'Glitzer': 'Glitter',
    'Rippstoff': 'Ribbed',
    'Spitze': 'Lace',
    'Strass': 'Rhinestones',
    'Karo': 'Plaid',
    'Pailletten': 'Sequins',
    'Netz': 'Fishnet',
    'Schlange': 'Snake',
}
TITLES = {  # shoe and stocking models
    'Barfuß': 'Barefoot',
    'Spitze Pumps': 'Pointed Pumps',
    'Riemchensandale': 'Strappy Sandal',
    'Plateau-Riemen': 'Platform Straps',
    'Mary-Jane': 'Mary Jane',
    'Metallic-Sandalette': 'Metallic Mule',
    'Glitzer-Gladiator': 'Glitter Gladiator',
    'Mesh-Bootie': 'Mesh Bootie',
    'Fischnetz-Bootie': 'Fishnet Bootie',
    'Stiefelette': 'Ankle Boot',
    'Plateau-Schnürboot': 'Platform Lace-up',
    'Pumps mit Riemen': 'Ankle-strap Pumps',
    'Doppelriemen-Boot': 'Double Strap Boot',
    'Blockabsatz-Boot': 'Block Heel Boot',
    'Peeptoe-Schnürer': 'Peep-toe Lace-up',
    'Peeptoe-Bootie': 'Peep-toe Bootie',
    'Kreuzriemen-Boot': 'Cross Strap Boot',
    'Holo-Bootie': 'Holo Bootie',
    'Overknee-Stiefel': 'Over-knee Boots',
    'Schnallenstiefel': 'Buckle Boots',
    'Plateaustiefel': 'Platform Boots',
    'Schnürstiefel': 'Lace-up Boots',
    'Schlangenstiefel': 'Snake Boots',
    'Schlangenplateau': 'Snake Platforms',
    'Leo geschnürt': 'Leopard Lace-up',
    'Leo-Plateau': 'Leopard Platforms',
    'Schnür & Schnallen': 'Laces & Buckles',
    'Keine': 'None',
    'Söckchen': 'Ankle Socks',
    'Kniestrümpfe': 'Knee Socks',
    'Overknees': 'Over-knees',
    'Overknees schräg': 'Slanted Over-knees',
    'Halterlose': 'Hold-ups',
    'Netzstrümpfe': 'Fishnets',
    'Hinten geschnürt': 'Laced Back',
}
MODES = {
    'korridor': 'corridor',
    'parcours': 'trap_course',
    'kammer': 'chamber',
    'spiegel': 'mirror',
    'rettung': 'rescue',
    'abwehr': 'defence',
    'jagd': 'hunt',
    'strom': 'blackout',
    'flucht': 'escape',
    'schrumpf': 'shrinking',
}


def translate(value, key=None):
    """Old settings structure -> new one, at any depth"""
    if isinstance(value, dict):
        return {SETTINGS.get(k, k): translate(v, k) for k, v in value.items()}
    if isinstance(value, list):
        return [translate(v, key) for v in value]
    if isinstance(value, str):
        return MATERIALS.get(value, value) if key == 'stoffe' else TITLES.get(value, value) if key == 'titel' else value
    return value


def migrate(folder):
    """Creates settings.json and scores.json from the files of an older version if they do not exist yet"""
    for old, new, convert in (
        ('figur.json', 'settings.json', translate),
        ('bestwert.json', 'scores.json', lambda a: {MODES.get(k, k): v for k, v in a.items()}),
    ):
        source, target = os.path.join(folder, old), os.path.join(folder, new)
        if os.path.exists(target) or not os.path.exists(source):
            continue
        try:
            with open(source, encoding='utf-8') as f:
                data = convert(json.load(f))
            with open(target, 'w', encoding='utf-8') as f:
                json.dump(data, f)
        except (OSError, ValueError, AttributeError):
            pass  # unreadable: start with the defaults


LEFTOVERS = {  # folder or file with German name from versions before 4.0: only what the game had calculated itself, per folder the file type
    'schnitte': '.npz',
    'toene': '.wav',
    'kopf': '.mhr',
    'raumklang.ini': '.ini',
}


def tidy(folder):
    """Removes calculated files of old versions (often several hundred MB). Other files stay, the old settings are kept under an English name"""
    for name, kind in LEFTOVERS.items():
        p = os.path.join(folder, name)
        if os.path.isfile(p):
            _remove(os.remove, p)
        for place, _, files in os.walk(p, topdown=False):
            for n in files:
                if n.endswith(kind):
                    _remove(os.remove, os.path.join(place, n))
            _remove(os.rmdir, place)  # only works if nothing else is in it
    for old, new, replacement in (
        ('figur.json', 'old_settings.json', 'settings.json'),
        ('bestwert.json', 'old_scores.json', 'scores.json'),
    ):
        old, new = os.path.join(folder, old), os.path.join(folder, new)
        if os.path.exists(old) and os.path.exists(os.path.join(folder, replacement)) and not os.path.exists(new):
            _remove(lambda p: os.rename(p, new), old)


def _remove(how, path):
    try:
        how(path)
    except OSError:
        pass  # in use or protected: next time
