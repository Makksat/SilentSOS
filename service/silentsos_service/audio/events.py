"""Map YAMNet / AudioSet labels to the few event groups SilentSOS cares about.

A group's score for one window is the maximum score of its member labels. These are
sound events, not emotions: "scream" means the AudioSet sound class, nothing about a
person's state.
"""

from __future__ import annotations

from typing import Dict, Mapping, Tuple

EVENT_GROUPS: Dict[str, Tuple[str, ...]] = {
    # YAMNet often scores real gunshots as "Explosion"; one group for both (dev split analysis).
    # "Cap gun" is left out: live test 2026-12-13, a hand clap scored 0.74 as "Cap gun".
    "gunshot": ("Gunshot, gunfire", "Machine gun", "Fusillade", "Artillery fire", "Explosion", "Boom"),
    "glass": ("Glass", "Shatter"),
    "impact": ("Smash, crash", "Breaking", "Slam", "Thump, thud", "Slap, smack", "Whack, thwack", "Bang"),
    "scream": ("Screaming", "Yell", "Shout"),
    "crying": ("Crying, sobbing", "Wail, moan"),
}

LABEL_TO_GROUP: Dict[str, str] = {label: group for group, labels in EVENT_GROUPS.items() for label in labels}


def group_scores(label_scores: Mapping[str, float]) -> Dict[str, float]:
    """Per-group max over member labels; every group is present (0.0 if absent)."""
    out = {group: 0.0 for group in EVENT_GROUPS}
    for label, score in label_scores.items():
        group = LABEL_TO_GROUP.get(label)
        if group is not None and score > out[group]:
            out[group] = float(score)
    return out


def top_label(label_scores: Mapping[str, float], group: str) -> str:
    """The member label with the highest score in this window (for the operator's display)."""
    best, best_score = EVENT_GROUPS[group][0], -1.0
    for label in EVENT_GROUPS[group]:
        score = label_scores.get(label, 0.0)
        if score > best_score:
            best, best_score = label, score
    return best
