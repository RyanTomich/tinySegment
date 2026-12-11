"""Recognize spoken object commands and keep their original words for the website."""
import re
import threading
from datetime import datetime

ROBOT_NAME = 'Bob'

_WAKE = re.compile(rf"(?:\b(?:hey|hi|okay)\b\s*,?\s*|^){re.escape(ROBOT_NAME)}(?=$|[\s,.:;!?])",
                   re.IGNORECASE)
_TRIM = ' \t\r\n.,!?;:"\''
_FILLERS = re.compile(
    r'^(?:please(?:\s+|$))?(?:(?:can|could|would) you(?:\s+|$))?'
    r'(?:help me(?:\s+|$))?(?:(?:where (?:are|is)|find|look for|show me|i need)(?:\s+|$))*',
    re.IGNORECASE)
_OBJECT = re.compile(r'\b(?:my|the|a|an)\s+(.+)$', re.IGNORECASE)


def _parse_command(text):
    wake = _WAKE.search(text)
    if wake is None:
        return None, []
    end = len(text.rstrip(_TRIM))
    request = text[wake.end():end].lstrip(_TRIM)
    rest = _FILLERS.sub('', request)
    found = _OBJECT.search(rest)
    target = (found.group(1) if found else rest).lstrip(_TRIM)
    if not target or target.casefold() in ('my', 'the', 'a', 'an'):
        return None, []
    # The extracted target is a suffix of the request, even if its words also occur earlier.
    start = end - len(target)
    parts = [('plain', text[:wake.start()]), ('wake', wake.group()), ('plain', text[wake.end():start]),
             ('object', target), ('plain', text[end:])]
    return target, [{'kind': kind, 'text': value} for kind, value in parts if value]


def extract_object(text):
    """Return the requested object from a finished line."""
    target, _ = _parse_command(text.strip())
    return target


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
        """Store a finished line and return its requested object, including repeats."""
        text = text.strip()
        object_name, fragments = _parse_command(text)
        with self._lock:
            self.heard = text
            self.live = self.heard
            self.time = datetime.now().strftime('%H:%M:%S')
            entry = {'time': self.time, 'text': text}
            if object_name:
                entry['fragments'] = fragments
                self.phrase = object_name
            self.transcripts.append(entry)
            del self.transcripts[:-40]
        return object_name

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
