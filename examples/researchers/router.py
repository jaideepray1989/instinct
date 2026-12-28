"""Route edits using validation feedback only."""


class Router:
    """A fixed prefix establishes the incumbent. Only new edits count as stalls."""

    def __init__(self, arm, prior):
        self.arm = arm
        self.agent = "Ada" if arm == "Hybrid" else arm
        self.prefix = len(prior)
        self.best = max(row["gain"] for row in prior if row.get("eligible"))
        self.stalls = 0
        self.first_bo = None
        self.steps = []

    def next(self, suite, history):
        # Decide just before an edit. A stall on the last slot cannot trigger a handoff.
        if self.arm == "Hybrid" and self.agent == "Ada" and self.stalls >= 2:
            self.first_bo = len(self.steps) + 1
            self.agent = "Bo"
        if self.first_bo is not None and suite == "discovery":
            # Bo indexes its own representation probes relative to the two fixed
            # trials. Ada's edits remain in the evaluator's selection pool.
            start = self.prefix + self.first_bo - 1
            return self.agent, history[: self.prefix] + history[start:]
        return self.agent, history

    def observe(self, row):
        previous = self.best
        if row.get("eligible") and row["gain"] > previous:
            self.best = row["gain"]
            self.stalls = 0
        else:
            self.stalls += 1
        self.steps.append(
            {
                "edit": len(self.steps) + 1,
                "agent": self.agent,
                "trial": row["trial"],
                "best_before": previous,
                "best_after": self.best,
                "stalls_after": self.stalls,
                "improved": self.best > previous,
            }
        )

    def record(self):
        return {"first_bo": self.first_bo, "steps": self.steps}
