"""A tiny hand-written lexicon so the pipeline logic can be tested offline."""
from wordfinder.lexicon import InMemoryLexicon
from wordfinder.types import Sense

SENSES = [
    Sense("acrophobia", "n", "an extreme or irrational fear of heights", (), ("phobia",)),
    Sense("vertigo", "n", "a feeling of dizziness, often when looking down from a height", ("dizziness",), ("symptom",)),
    Sense("anxiety", "n", "a feeling of worry or unease about something uncertain", ("worry",), ("emotion",)),
    Sense("phobia", "n", "an irrational and excessive fear of an object or situation", (), ("fear",)),
    Sense("claustrophobia", "n", "an extreme fear of enclosed spaces", (), ("phobia",)),
    Sense("high", "a", "a long way up from the ground; tall in height", (), ()),
    Sense("sprint", "v", "to run at full speed over a short distance", (), ("run",)),
    Sense("sprint", "n", "a short fast race", (), ("race",)),
    Sense("jog", "v", "to run at a steady slow pace for exercise", (), ("run",)),
    Sense("run", "v", "to move quickly on foot", (), ("travel",)),
    Sense("joyful", "a", "feeling or showing great pleasure and happiness", ("glad",), ()),
    Sense("glad", "a", "feeling pleasure or happiness about something", ("joyful",), ()),
    Sense("happy", "a", "feeling or showing pleasure or contentment", (), ()),
]


def make_lexicon():
    return InMemoryLexicon(SENSES)
