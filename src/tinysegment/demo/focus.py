"""Pull an object name out of a finished 'hey Bob, ...' line."""
import re
import threading
from datetime import datetime

ROBOT_NAME = 'Bob'

_WAKE = re.compile(rf"\bhey\s*,?\s*{re.escape(ROBOT_NAME)}\b\s*[,:]?\s*(.*)$", re.IGNORECASE)
_FILLERS = re.compile(
    r'^(?:please\s+)?(?:can you\s+|could you\s+|would you\s+)?'
    r'(?:help me\s+)?(?:where (?:are|is)\s+|find\s+|look for\s+|show me\s+|i need\s+)*',
    re.IGNORECASE)
_OBJECT = re.compile(r'\b(?:my|the|a|an)\s+(.+)$', re.IGNORECASE)


def extract_object(text):
    """Return the object after 'hey Bob', or None when the line is not a command."""
    match = _WAKE.search(text.strip())
    if match is None:
        return None
    rest = _FILLERS.sub('', match.group(1)).strip(' \t.,!?;:"\'')
    found = _OBJECT.search(rest)
    phrase = found.group(1) if found else rest
    phrase = phrase.strip(' \t.,!?;:"\'')
    return phrase or None


class Focus:
    """Latest live line, the last finished line, and the object extracted from it."""

    def __init__(self):
        self.phrase = ''
        self.heard = ''
        self.live = ''
        self.time = ''
        self.transcripts = []
        self._lock = threading.Lock()

    def set_live(self, text):
        with self._lock:
            self.live = text

    def finish(self, text):
        """Store a finished line. Return a new object name, or None when the target is unchanged."""
        object_name = extract_object(text)
        with self._lock:
            self.heard = text.strip()
            self.live = self.heard
            self.time = datetime.now().strftime('%H:%M:%S')
            self.transcripts.append({'time': self.time, 'text': self.heard})
            del self.transcripts[:-40]
            if object_name and object_name != self.phrase:
                self.phrase = object_name
                return object_name
        return None

    def clear_transcripts(self):
        with self._lock:
            self.transcripts.clear()
            self.heard = ''
            self.live = ''
            self.time = ''

    def snapshot(self):
        with self._lock:
            return {
                'phrase': self.phrase, 'heard': self.heard, 'live': self.live, 'time': self.time,
                'transcripts': list(self.transcripts),
            }
