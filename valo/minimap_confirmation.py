"""Causal publication of new player tracks after repeated direct observations."""
from dataclasses import dataclass
from valo.minimap_continuity import LOCAL_PORTRAITS


@dataclass
class Evidence:
    first_s: float
    reads: int = 0
    confirmed: bool = False


class PlayerConfirmation:
    def __init__(self, frames=1):
        if frames not in (1, 2, 4):
            raise ValueError("Confirm players after 1, 2 or 4 observations")
        self.frames = frames
        self.players = {}
        self.last_s = None

    def apply(self, tracks, candidates, timestamp_s):
        if self.frames == 1:
            return tracks
        if self.last_s is not None and timestamp_s <= self.last_s:
            self.players.clear()
        self.last_s = timestamp_s
        direct = {tuple(c["center"]) for c in candidates
                  if c["kind"] == "player" and c.get("source") not in LOCAL_PORTRAITS}
        output = []
        current = set()
        for row in tracks:
            if row["kind"] != "player":
                output.append(row)
                continue
            key = row["id"]
            state = self.players.get(key)
            if row["status"] == "ended":
                if state and state.confirmed:
                    output.append(row)
                continue
            current.add(key)
            if state is None:
                state = self.players[key] = Evidence(timestamp_s)
            if not state.confirmed:
                observed = row["status"] == "visible" and tuple(row["center"]) in direct
                state.reads = state.reads + 1 if observed else 0
                if state.reads < self.frames:
                    continue
                state.confirmed = True
                row = {**row, "confirmation_delay_s": timestamp_s - state.first_s}
            output.append(row)
        self.players = {k: v for k, v in self.players.items() if k in current}
        # A published group cannot disclose a teammate whose own track is still tentative.
        confirmed = {k for k, state in self.players.items() if state.confirmed}
        return [{**row, "members": [k for k in row["members"] if k in confirmed],
                 "alternatives": [k for k in row["alternatives"] if k in confirmed]}
                if row.get("members") or row.get("alternatives") else row for row in output]
