#Turn stable sign predictions into letters and completed words.
import time
import config


class Speller:
    def __init__(self, commit_frames=None, release_frames=None,
                 word_gap_seconds=None, confidence_threshold=None):
        self.commit_frames = config.COMMIT_FRAMES if commit_frames is None else commit_frames
        self.release_frames = config.RELEASE_FRAMES if release_frames is None else release_frames
        self.word_gap_seconds = config.WORD_GAP_SECONDS if word_gap_seconds is None else word_gap_seconds
        self.confidence_threshold = (config.CONFIDENCE_THRESHOLD if confidence_threshold is None
                                     else confidence_threshold)
        self.clear()

    def clear(self):
        self.word = ""
        self.finished = []
        self.candidate = None
        self.held = 0
        self.locked = None
        self.absent = 0
        self.last_commit = None

    def feed(self, sign, confidence=1.0, now=None):
        """Process one prediction; return a newly accepted sign, if any."""
        now = time.monotonic() if now is None else now
        if not sign or confidence < self.confidence_threshold:
            return self._nothing(now)

        self.absent = 0
        self.held = self.held + 1 if sign == self.candidate else 1
        self.candidate = sign
        if self.held < self.commit_frames or sign == self.locked:
            return None

        self.locked = sign
        self.last_commit = now
        if len(sign) > 1:
            self.end_word()
            self.finished.append(sign.replace("_", " "))
        else:
            self.word += sign
        return sign

    def _nothing(self, now):
        self.absent += 1
        self.candidate = None
        self.held = 0
        if self.absent >= self.release_frames:
            self.locked = None
        if (self.word and self.last_commit is not None
                and now - self.last_commit >= self.word_gap_seconds):
            self.end_word()
        return None

    def take_word(self):
        return self.finished.pop(0) if self.finished else None

    def end_word(self):
        if self.word:
            self.finished.append(self.word)
            self.word = ""

    def progress(self):
        return min(self.held / self.commit_frames, 1.0) if self.candidate and self.commit_frames > 0 else 0.0


if __name__ == "__main__":
    s = Speller(commit_frames=3, release_frames=2, word_gap_seconds=1, confidence_threshold=0.6)
    for i in range(3):
        s.feed("H", 0.9, i * 0.1)
    for i in range(2):
        s.feed(None, now=0.3 + i * 0.1)
    for i in range(3):
        s.feed("I", 0.9, 0.5 + i * 0.1)
    s.feed(None, now=2.0)
    assert s.take_word() == "HI"
    print("Speller test passed")
