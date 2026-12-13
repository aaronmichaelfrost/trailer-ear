"""trailer_ear — hear a song the way a game-trailer editor does.

Pipeline:  audio (+ optional stems) -> grid -> structure -> signal features
           -> event detectors -> energy arc / functional labels -> cuttability
           -> (optional) AI listener -> SongMap (JSON / EDL / PNG).
"""

from .schema import SongMap
from .fuse import analyze

__all__ = ["SongMap", "analyze"]
__version__ = "0.1.0"
