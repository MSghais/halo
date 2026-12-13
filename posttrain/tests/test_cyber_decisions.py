"""Recompute the answers from the text shown to the model."""

import re
import unittest
from collections import Counter

from posttrain.hub.tasks.cyber.decisions import cases


def access_answer(prompt, options):
    now, verb, tenant = re.search(r"At (\d+):00 UTC, which request to (\w+) a (\w+)", prompt).groups()
    matches = []
    for i, option in enumerate(options):
        role, scope, window, status = option.split(" | ")
        start, end = map(int, re.findall(r"(\d+):00", window))
        if (role == "editor" or (role == "reader" and verb == "read")) and (
            scope.split()[1] in (tenant, "global") and status == "active" and start <= int(now) < end
        ):
            matches.append(i)
    (answer,) = matches
    return answer


def patch_answer(prompt, options):
    critical, high = map(int, re.findall(r"(\d+) hours", prompt))
    late = {}
    for i, option in enumerate(options):
        severity, exposure, age, exception = option.split(" | ")
        if exception == "no exception":
            due = critical if severity == "critical" else high
            late[i] = int(age.split()[1]) - due / (2 if exposure == "public" else 1)
    return max(late, key=late.get)


def recovery_answer(prompt, options):
    cutoff = int(re.search(r"(\d+):00", prompt)[1])
    safe = {}
    for chain in prompt.splitlines()[1:]:
        for label, hour, checksum in re.findall(r"(\d+) at (\d+):00 \((\w+)\)", chain):
            if checksum == "fail" or int(hour) >= cutoff:
                break
            safe[int(hour)] = label
    return options.index(safe[max(safe)])


class CyberDecisionTest(unittest.TestCase):
    def test_scoring(self):
        for name, solve in (("access", access_answer), ("patch", patch_answer), ("recovery", recovery_answer)):
            data = cases(name)["test"]
            self.assertEqual(len(set(data["question"])), 100)
            self.assertEqual(Counter(data["answer"]), dict.fromkeys(range(4), 25))
            for row in data:
                prompt, choices = row["question"].rsplit("\nA. ", 1)
                options = re.split(r"\n[B-D]\. ", choices.removesuffix("\nAnswer:"))
                self.assertEqual(len(set(options)), 4)
                self.assertEqual(solve(prompt, options), row["answer"])
