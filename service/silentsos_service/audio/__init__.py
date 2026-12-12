"""Advisory audio event detection (gunshot, glass, impact, scream, ...).

Audio stays in memory only: windows are classified and dropped; only the event group,
its score and a monotonic time leave this package. Never creates or blocks incidents.
"""
