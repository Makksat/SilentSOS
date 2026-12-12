"""Optional distress-pose classifier on 21 hand landmarks (experimental, shadow only).

Never decides an alert: the deterministic 5 s palm and critical-sequence rules stay
authoritative. Inference is pure numpy; weights are a small JSON file.
"""
