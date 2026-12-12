"""SilentSOS local core service (step 1 of the Python move).

Runs only on this machine: binds 127.0.0.1, stores incident metadata only,
never persists frames, landmarks or biometric data, and never contacts
emergency services (dispatch is always simulated).
"""

__version__ = "0.1.0"
