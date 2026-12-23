"""Round lifecycle for the optional, frozen Blind Challenge game."""
from __future__ import annotations

import json
import os
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4

from .blind_classifier import EvaluationSessionTracker


class GameSession:
    def __init__(self, directory: Path, classes, tracker: EvaluationSessionTracker):
        self.path = directory / ("game_" + datetime.now().strftime("%Y%m%d_%H%M%S_") + uuid4().hex[:8] + ".json")
        self.tracker = tracker
        self.classes = tuple(classes)
        self.records = []
        self.round = 0
        self.phase = "ready"
        self.dev = False
        self.pending = None
        self.choice = None
        self.error = ""
        self.quiet_since = None
        self.zero = GloveZero()
        self.blocked = ""
        self.message = ""
        self.touch_count = 0

    def begin(self):
        self.round += 1
        self.pending = self.choice = None
        self.touch_count = 0
        self.message = ""
        self.arm()

    def arm(self):
        self.phase = "arming"
        self.quiet_since = None

    def accepts(self, t, touching, fault=False):
        if self.dev:
            return True
        if fault and self.phase in ("playing", "arming"):
            self.phase = "paused"
            self.message = "Sensor fault. Check the glove before resuming."
        if self.phase == "arming":
            if touching:
                self.quiet_since = None
            elif self.quiet_since is None:
                self.quiet_since = t
            elif t - self.quiet_since >= 0.25:
                self.phase = "playing"
                self.message = ""
        return self.phase == "playing"

    def reveal(self, pred, eid, touches, elapsed, retry, uncertain):
        if self.phase != "playing" or self.dev:
            return
        self.pending = dict(exploration_id=eid, predicted_label=pred.predicted_class,
                            confidence=float(pred.confidence), n_touches=int(touches),
                            recognition_time_s=float(elapsed), used_retry=bool(retry),
                            is_uncertain=bool(uncertain), is_ood=bool(pred.is_ood))
        self.touch_count = touches
        self.phase = "result"

    def actions(self):
        if self.dev:
            return ["game", "stop"]
        if self.phase == "stopped":
            return []
        if self.phase == "zeroing":
            return ["cancel"]
        if self.phase in ("ready", "arming", "playing", "paused"):
            return [{"ready":"start", "paused":"resume"}.get(self.phase,"pause"), "zero"]
        if self.phase == "choose":
            return ["pick_"+str(i) for i in range(len(self.classes))] + ["back"]
        if self.phase == "result":
            return (["choose", "skip"] if self.pending["is_ood"] else ["yes", "no", "skip"])
        return {"confirm": ["submit", "back"],
                "scored": ["next"]}[self.phase]

    def _write(self, records, stopped=False):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix(".tmp")
        with temp.open("w", encoding="utf-8") as f:
            json.dump(dict(session=self.path.stem, mode="eval", stopped=stopped,
                           classes=self.classes, rounds=records), f, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        temp.replace(self.path)

    def _save(self, status, label=None, stopped=False):
        row = dict(self.pending or {})
        row.update(round=self.round, status=status, true_label=label,
                   utc=datetime.now(timezone.utc).isoformat(), n_touches=self.touch_count)
        if label is not None:
            row["correct"] = label == row["predicted_label"] and not row["is_ood"]
        rows = self.records + [row]
        self._write(rows, stopped)
        self.records = rows
        if label is not None:
            self.tracker.record(true_label=label, **self.pending)
        self.choice = label
        self.phase = "scored"

    def act(self, action):
        """Return a runner directive. Persist before scoring, including on retry."""
        if self.phase == "stopped" or action not in self.actions() + ["dev", "stop"]:
            return
        self.error = ""
        try:
            if action in ("stop", "game", "dev"):
                if self.phase not in ("ready", "scored") and not (self.phase == "zeroing" and self.after_zero == "ready"):
                    self._save("incomplete", stopped=action == "stop")
                elif action == "stop":
                    self._write(self.records, True)
                if action == "stop":
                    self.phase = "stopped"
                    return "quit"
                self.dev = action == "dev"
                self.phase = "ready"
                self.pending = self.choice = None
                self.touch_count = 0
                self.message = ""
                return "switch"
            if action == "zero":
                self.after_zero = self.phase if self.phase in ("ready", "paused") else "arming"
                self.zero.samples.clear()
                self.phase = "zeroing"
                self.message = "Hands off for one second."
                return "change"
            if action == "cancel":
                self.phase = self.after_zero
                self.quiet_since = None
                self.message = "Zero cancelled."
                return "change"
            if action in ("start", "next"):
                self.begin()
                return "start"
            if action == "pause":
                self.phase = "paused"
                self.message = ""
            elif action == "resume":
                self.arm()
            elif action in ("no", "choose"):
                self.phase = "choose"
            elif action == "back":
                self.phase = "choose" if self.phase == "confirm" else "result"
                self.choice = None
            elif action.startswith("pick_"):
                self.choice = self.classes[int(action[5:])]
                self.phase = "confirm"
            elif action == "skip":
                self._save("skipped")
            elif action in ("yes", "submit"):
                self._save("scored", self.pending["predicted_label"] if action == "yes" else self.choice)
        except OSError as exc:
            self.error = "Save failed. Check storage and retry."
            print("[GAME]", self.error, exc)
            return "error"
        return "change"


class GloveZero:
    """Explicit hands-free, session-local tare. Never infer a zero from a held press."""

    def __init__(self):
        self.offsets = {}
        self.samples = []

    def sample(self, now, frames, fault=False):
        import numpy as np

        if fault or any(not len(points) for _, points in frames.values()):
            self.samples.clear()
            return "Sensor unavailable. Check the glove."
        self.samples.append((now, frames))
        if now - self.samples[0][0] < 1:
            return None
        batch, self.samples = self.samples, []
        if len(batch) < 15:
            return "Too few frames. Try again."
        offsets = {}
        for name in frames:
            forces = np.array([s[name][0] for _, s in batch])
            points = [s[name][1] for _, s in batch]
            if len({len(p) for p in points}) != 1 or np.ptp(forces[:, 2]) > .35:
                return name + " moved. Release and retry."
            if forces[:, 2].max() > 4:
                return name + " under load. Loosen glove and retry."
            offsets[name] = (np.median(forces, axis=0), np.rint(np.median(points, axis=0)).astype(int))
        self.offsets = offsets
        return "OK"

    def apply(self, name, force, points):
        import numpy as np

        if name not in self.offsets:
            return force, points
        bias, base = self.offsets[name]
        adjusted = np.subtract(force, bias)
        adjusted[2] = max(0., adjusted[2])
        if len(points) == len(base):
            pts = np.subtract(np.asarray(points, dtype=int), base)
            pts[:, 2] = np.maximum(0, pts[:, 2])
            points = pts.tolist()
        return tuple(adjusted), points
