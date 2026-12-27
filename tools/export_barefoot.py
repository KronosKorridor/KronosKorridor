"""Barefoot: the flat bare foot of the base model, unchanged and with toes.
Adds the entries barefoot_* to data/character.npz. Uses the helpers from export_foot.py."""

import os

HERE = os.path.dirname(os.path.abspath(__file__))
heads = open(os.path.join(HERE, 'export_foot.py')).read().split("\nnew = {")[0]
exec(compile(heads, os.path.join(HERE, 'export_foot.py'), 'exec'), globals())
new = {
    'barefoot_' + a: b
    for a, b in mesh('barefoot', P0, [F[i] for i in leg], HALF_WIDTH, f.B['texco'], [FU[i] for i in leg]).items()
}
old.update(new)
np.savez_compressed(Z + 'character.npz', **old)
print({a: b.shape for a, b in new.items()}, 'Sole', new['barefoot_v'][:, 2].min())
