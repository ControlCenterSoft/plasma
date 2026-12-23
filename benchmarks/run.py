"""Reproducible synthetic comparisons; results are not hardware benchmarks."""
import json
from dataclasses import asdict

from plasma.simulator import generate_trace, simulate


def main():
    report = {}
    for capacity in (0, 8, 32, 96):
        trace = generate_trace()
        report[str(capacity)] = {
            policy: asdict(simulate(trace, capacity, policy=policy))
            for policy in ("lru", "frequency")
        }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
