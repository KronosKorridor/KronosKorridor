"""Hairstyles: name in the editor, mesh in data/hair.npz (tools/export_hair.py) and picture data/hair_<mesh>.png"""

import os
import numpy as np

HAIRSTYLES = [
    ('Ponytail', None),
    ('Long & loose', 'long01'),
    ('Braid', 'braid01'),
    ('Braided Bun', 'bun'),
    ('Bob', 'bob01'),
    ('Bob with Bangs', 'bob02'),
    ('Choppy', 'short03'),
    ('Pixie', 'short02'),
    ('Short', 'short01'),
]


class Hairstyles:
    def __init__(self, folder):
        self.d = np.load(os.path.join(folder, 'hair.npz'))
        self.da = {}

    def fetch(self, name):
        if name not in self.da:
            self.da[name] = {k: self.d[f'{name}.{k}'] for k in ('v', 'n', 'uv', 'i', 'w', 't')}
        return self.da[name]

    def apply(self, game, character, index, body=None):
        """Swaps the hair of a character; the ponytail is part of the base mesh"""
        old = character.find('hair')
        name = HAIRSTYLES[index][1]
        for p in character.findAllMatches('hairstyle'):
            p.removeNode()
        if body is not None:
            body.set_hair_cone(self.fetch(name)['v'] if name else None)
        if name is None:
            old.show()
            return
        q = self.fetch(name)
        old.hide()
        p = game.make_mesh(
            'hairstyle',
            q['t'],
            vertex=q['v'],
            normal=q['n'],
            texcoord=q['uv'],
            gi=q['i'].astype('f4'),
            gw=q['w'],
            kl=np.zeros((len(q['v']), 4)),
        )
        p.reparentTo(character)
        p.setState(old.getState())
        p.show()
        p.setShaderInput('image', game._tex('hair_%s.png' % {'bun': 'braid01'}.get(name, name)))
        game._everywhere(p)
