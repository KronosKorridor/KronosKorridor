"""The round report: what hit her, what she avoided, how often she got free. Appears at the end of a round on the right."""

from direct.gui.DirectGui import DirectFrame
from panda3d.core import TextNode

from language import Label

NAMES = {
    '': 'normal balls',
    'late': 'late fuses',
    'mother': 'mother balls',
    'decoy': 'decoys',
    'twins': 'twins',
    'ice': 'ice balls',
    'small': 'lying balls',
}
ROWS = 10


class Report:
    def __init__(self, game, font):
        self.s = game
        self.frame = DirectFrame(parent=game.a2dRightCenter, frameSize=(-0.92, -0.04, -0.33, 0.47), frameColor=(0, 0.012, 0.025, 0.72))
        text = lambda x, y, size, al, fg: Label(
            text='', pos=(x, y), scale=size, align=al, parent=self.frame, font=font, fg=fg, shadow=(0, 0, 0, 0.6), mayChange=True
        )
        text(-0.87, 0.39, 0.046, TextNode.ALeft, (1, 1, 1, 0.95)).setText('ROUND REPORT')
        self.rows = [
            (
                text(-0.87, 0.315 - i * 0.070, 0.033, TextNode.ALeft, (0.72, 0.8, 0.88, 1)),
                text(-0.09, 0.315 - i * 0.070, 0.033, TextNode.ARight, (1, 1, 1, 0.95)),
            )
            for i in range(ROWS)
        ]
        self.frame.hide()
        self.reset()

    def reset(self):
        self.hits = {}
        self.missed = self.freed = self.torn = self.most = self.shots = self.cannons = 0
        self.closest = None  # seconds left when she broke free
        self.peak = 0.0
        self.frame.hide()

    # ---- counting
    def hit(self, b):
        """a ball sticks to her now"""
        if b.counted or b.owner == 'player':
            return
        b.counted = True
        kind = b.type or ('ice' if b.ice else '' if b.shot else 'small')
        self.hits[kind] = self.hits.get(kind, 0) + 1

    def miss(self, b):
        """a shot landed on a wall or the floor; True if she really dodged it"""
        if not b.shot or b.counted or b.landed or b.type == 'decoy' or b.owner == 'player':
            return False
        b.landed = True
        self.missed += 1
        return True

    def shed(self, n):
        if n:
            self.freed += 1
            self.torn += n
            self.most = max(self.most, n)

    def broke_free(self, n, left):
        self.shed(n)
        self.closest = left if self.closest is None else min(self.closest, left)

    # ---- display
    def show(self):
        s = self.s
        n = sum(self.hits.values())
        if s.hunting:
            L = [
                ('Shots', str(self.shots)),
                ('Hits', f'{n}  ({100 * n // max(1, self.shots)} %)'),
                ('Missed', str(max(0, self.shots - n))),
                ('Cannon changes', str(self.cannons)),
                ('She tore herself free', f'{self.freed} x'),
                ('Most torn off at once', str(self.most)),
                ('Most she was stuck', f'{self.peak * 100:.0f} %'),
            ]
        else:
            L = [('Hits', str(n)), ('Dodged', str(self.missed))]
            if n:
                worst = max(self.hits, key=self.hits.get)
                L.append(('Most hits by', f'{NAMES[worst]} ({self.hits[worst]})'))
            L += [
                ('Freed yourself', f'{self.freed} x'),
                ('Balls torn off', str(self.torn)),
                ('Most torn off at once', str(self.most)),
            ]
            if self.closest is not None:
                L.append(('Closest call', f'{self.closest:.1f} s left'))
            L.append(('Time', f'{int(s.duration) // 60}:{int(s.duration) % 60:02d}'))
            if s.chamber and not (s.sandbox or s.escape or s.tagging or s.resists):
                L.append(('Best', f'{int(s.best_time) // 60}:{int(s.best_time) % 60:02d}'))
        for i, (a, b) in enumerate(self.rows):
            a.setText(L[i][0] if i < len(L) else '')
            b.setText(L[i][1] if i < len(L) else '')
        h = 0.36 - len(L) * 0.070
        self.frame['frameSize'] = (-0.92, -0.04, h, 0.47)
        self.frame.show()

    def hide(self):
        self.frame.hide()
