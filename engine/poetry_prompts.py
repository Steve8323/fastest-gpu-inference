"""Hard, high-entropy poetry benchmarks (zero coding, zero math, zero boilerplate) + anti-degeneration metrics."""
import json
import os

POETRY_PROMPTS = [
    dict(id='sonnet_lighthouse', form='Petrarchan sonnet',
         text=('Write a rich, original 40-line poetic sequence made of three linked Petrarchan sonnets about a lone '
               'lighthouse keeper watching a late-November gale gather over basalt cliffs. Use strict iambic rhythm, '
               'concrete salt-and-iron imagery, and avoid clichés.')),
    dict(id='villanelle_subway', form='villanelle + coda',
         text=('Write a villanelle followed by a 24-line lyrical coda about forgotten, bricked-up subway stations '
               'beneath a sleeping metropolis, where rainwater drips across ceramic tiles and old timetables peel from '
               'the walls. Focus on vivid sensory detail and haunting musicality.')),
    dict(id='ballad_cartographer', form='narrative ballad',
         text=('Compose a long narrative ballad (at least 14 quatrains in alternating ballad meter with crisp ABCB '
               'rhymes) about a sixteenth-century cartographer hired to chart an archipelago whose islands rearrange '
               'themselves with every spring tide.')),
    dict(id='blankverse_clockmaker', form='blank verse monologue',
         text=('Write a sustained blank-verse dramatic monologue (roughly 50 lines of unrhymed iambic pentameter) '
               'spoken by an aging cathedral clockmaker disassembling a sixteenth-century astronomical clock on the '
               'night before the city switches to electric chimes.')),
    dict(id='elegy_glacier', form='free verse elegy',
         text=('Write an extended free-verse elegy (at least 45 lines across varied stanzas) for a retreating alpine '
               'glacier, told through the sounds of meltwater tunnels, moraine gravel, trapped ancient pollen, and '
               'migratory birds crossing the newly exposed ridge.')),
    dict(id='sestina_salt', form='sestina',
         text=('Write a complete sestina (six six-line stanzas plus a three-line envoi) using the six end-words '
               'salt, glass, lantern, tide, cedar, and ash. Set the poem in a coastal boatyard at the end of winter.')),
    dict(id='ghazal_trains', form='ghazal',
         text=('Write an original 14-couplet English ghazal about insomnia, sodium streetlights, and distant freight '
               'trains crossing a prairie valley at three in the morning. Maintain a striking recurring refrain and '
               'internal rhyme, ending with a signature final couplet.')),
    dict(id='ode_bridge', form='ode',
         text=('Write an elaborate Romantic ode (six ten-line stanzas) addressed to a rusted cantilever iron bridge '
               'spanning a fog-bound industrial river at dawn, weaving together metallurgy, swallows nesting in the '
               'rivets, and barges moving unseen below.')),
    dict(id='ekphrastic_pears', form='ekphrastic verse',
         text=('Write a 48-line ekphrastic poem closely observing an imaginary seventeenth-century Dutch still-life '
               'painting containing bruised winter pears, a tarnished pewter pitcher, a cracked walnut, a linen napkin, '
               'and a tallow candle that has just been blown out.')),
    dict(id='terzarima_conservatory', form='terza rima',
         text=('Write a long poem in strict terza rima (at least 16 tercets plus a closing single line, ABA BCB CDC...) '
               'describing a walk through a shattered Victorian glass botanical conservatory reclaimed by wild figs, '
               'ferns, and winter moss.')),
    dict(id='haiku_cedar', form='linked haiku sequence',
         text=('Compose a sequence of 18 linked haiku with brief lyrical prose interludes (haibun style) following a '
               'single gnarled mountain cedar tree through twelve months of snowmelt, monsoon rain, lightning, autumn '
               'lichen, and deep winter frost.')),
    dict(id='elegiac_star', form='metered elegiac',
         text=('Write a 50-line poem in alternating tetrameter and trimeter about a solitary mountaintop astronomer '
               'logging the final dimming weeks of a red supergiant on glass photographic plates as snow seals the '
               'observatory road.')),
]


def load_poetry_1k(gutenberg_dir=None):
    """Six ~900-1000 token literary passages followed by original long-poem composition tasks."""
    local_json = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'poetry_1k.json')
    if os.path.exists(local_json):
        return json.loads(open(local_json).read())
    specs = [
        ('moby_ode', 'pg2701.txt', 28000,
         'Drawing on the atmosphere, maritime detail, and cadence of the passage above (without quoting or copying its lines), '
         'compose an original 45-line narrative poem in metered stanzas about a whaler\'s watchman standing on a frozen deck under an eclipse.'),
        ('moby_elegy', 'pg2701.txt', 140000,
         'Inspired by the imagery and mood of the excerpt above (without copying phrases), write a 45-line free-verse elegy '
         'from the perspective of an abyssal Leviathan listening to wooden hulls creak far above the thermocline.'),
        ('dracula_villanelle', 'pg345.txt', 25000,
         'Inspired by the nocturnal mood of the passage above (without copying it), compose an original 45-line gothic poem in '
         'strict rhyming quintains set on a Carpathian mountain pass during a wolf-haunted blizzard.'),
        ('dracula_sonnets', 'pg345.txt', 110000,
         'Inspired by the coastal storm atmosphere above (without copying its text), write a sequence of three original sonnets '
         'about a derelict schooner drifting into a silent harbor under green moonlight.'),
        ('middlemarch_monologue', 'pg145.txt', 35000,
         'Reflecting on the provincial stillness and interiority of the passage above (without summarizing or copying it), '
         'write a 45-line blank-verse dramatic monologue by a nineteenth-century botanist pressing wildflowers in a rainy parlor.'),
        ('pride_ballad', 'pg1342.txt', 22000,
         'Inspired by the ironies and autumn landscapes of the world above (without copying the prose), compose an original '
         '12-stanza lyrical ballad about an unmailed letter carried across a Derbyshire moor as dusk settles.'),
    ]
    out = []
    for pid, fn, offset, task in specs:
        p = os.path.join(gutenberg_dir, fn)
        txt = open(p, errors='ignore').read()
        chunk = txt[offset:offset + 4100]
        # Clean cut at paragraph/sentence boundaries
        s0 = chunk.find('\n\n')
        if 0 <= s0 < 600:
            chunk = chunk[s0 + 2:]
        s1 = chunk.rfind('. ')
        if s1 > 2800:
            chunk = chunk[:s1 + 1]
        out.append(dict(id=pid, form='1K literary poetry', text=f'Literary context:\n\n{chunk.strip()}\n\nTask:\n{task}'))
    return out


def text_metrics(token_ids):
    """Anti-degeneration metrics on emitted token ids: distinct-2, distinct-3, repeated 4-gram ratio."""
    n = len(token_ids)
    if n < 4:
        return dict(n=n, distinct2=1.0, distinct3=1.0, rep4=0.0)
    b2 = list(zip(token_ids, token_ids[1:]))
    b3 = list(zip(token_ids, token_ids[1:], token_ids[2:]))
    b4 = list(zip(token_ids, token_ids[1:], token_ids[2:], token_ids[3:]))
    d2 = len(set(b2)) / max(1, len(b2))
    d3 = len(set(b3)) / max(1, len(b3))
    rep4 = 1.0 - len(set(b4)) / max(1, len(b4))
    return dict(n=n, distinct2=round(d2, 4), distinct3=round(d3, 4), rep4=round(rep4, 4))
