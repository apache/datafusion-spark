#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
# SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

"""Differential fuzzer for `JavaRegex` against JDK 17.

It generates random patterns, runs them through `oracle/Oracle.java` to get Java's answers,
compares those with `JavaRegex` (the `fuzz` test in `tests/java_regex.rs`), and shrinks each
difference to a small pattern. The output is a list of `p:` and `i:` lines that can be pasted
into `cases.txt`.

    python3 tests/java_regex/fuzz.py --seed 1 --count 5000

Nothing here is derived from the JDK: the patterns come from a small grammar written for this
file, and Java's answers come from running a JVM.
"""
import argparse
import os
import random
import re
import subprocess
import sys
import tempfile

MAX_LENGTH = 60
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))

# Characters for inputs and for literals in patterns. Includes characters whose case, class or
# line-terminator behavior differs between Java and the regex crate.
INPUT_CHARS = ["a", "a", "a", "b", "b", "k", "k", "x", " ", "-", "_", "1", "A", "K",
               "\\n", "\\r", "\\u{85}", "\\u{2028}", "\\u{E9}", "\\u{212A}", "\\u{17F}",
               "\\u{1F600}", "\\u{1D49C}", "\\u{301}"]
LITERALS = ["a", "a", "a", "b", "b", "k", "k", "x", " ", "-", "_", "1", "A", "\\n",
            "\\u00E9", "\\x{212A}"]
CLASSES = ["[ab]", "[^a]", "[a-c]", "[^ab]", "\\d", "\\w", "\\s", "\\D", "\\W", "\\S", "\\h",
           "\\v", ".", ".", "\\p{L}", "\\p{Lu}", "\\p{Alpha}", "\\p{IsLatin}", "[a-c&&[^b]]",
           "[\\w&&[^a]]", "[a-z[0-9]]"]
ASSERTIONS = ["^", "$", "\\b", "\\B", "\\A", "\\z", "\\Z", "\\G"]
FLAGS = ["(?i)", "(?m)", "(?s)", "(?x)", "(?u)", "(?U)", "(?d)", "(?iu)", "(?-i)"]


class Gen:
    def __init__(self, rng):
        self.rng = rng
        self.groups = 0
        self.names = []
        # the weights differ per pattern so some patterns are mostly zero-width things
        self.zero_width_heavy = rng.random() < 0.35

    def pick(self, weighted):
        total = sum(w for w, _ in weighted)
        r = self.rng.uniform(0, total)
        for w, f in weighted:
            r -= w
            if r <= 0:
                return f()
        return weighted[-1][1]()

    def quantifier(self):
        r = self.rng
        q = r.choice(["?", "*", "+", "?", "*", "+", "{0}", "{1}", "{2}", "{3}", "{0,1}",
                      "{0,2}", "{1,2}", "{2,3}", "{1,}", "{2,}", "{0,}", "{1,1}"])
        suffix = r.choice(["", "", "", "", "?", "+"])
        return q + suffix

    def piece(self, depth):
        atom = self.atom(depth)
        if self.rng.random() < (0.5 if self.zero_width_heavy else 0.35):
            return atom + self.quantifier()
        return atom

    def seq(self, depth):
        n = self.rng.choice([1, 1, 2, 2, 3])
        return "".join(self.piece(depth) for _ in range(n))

    def alt(self, depth):
        branches = self.rng.choice([1, 1, 1, 1, 2, 2])
        return "|".join(self.seq(depth) for _ in range(branches))

    def group(self, depth):
        r = self.rng
        body_depth = depth - 1
        kind = r.choice(["cap", "cap", "cap", "non", "non", "named", "atomic", "ahead",
                         "nahead", "behind", "nbehind"])
        if kind == "cap":
            self.groups += 1
            return "(" + self.alt(body_depth) + ")"
        if kind == "non":
            return "(?:" + self.alt(body_depth) + ")"
        if kind == "named":
            self.groups += 1
            name = r.choice("nmp") + str(len(self.names))
            self.names.append(name)
            return "(?<" + name + ">" + self.alt(body_depth) + ")"
        if kind == "atomic":
            return "(?>" + self.alt(body_depth) + ")"
        prefix = {"ahead": "(?=", "nahead": "(?!", "behind": "(?<=", "nbehind": "(?<!"}[kind]
        return prefix + self.alt(body_depth) + ")"

    def atom(self, depth):
        r = self.rng
        if self.zero_width_heavy:
            weighted = [
                (12, lambda: r.choice(LITERALS)),
                (8, lambda: r.choice(ASSERTIONS)),
                (6, lambda: "()"),
                (6, lambda: "(?=" + r.choice(LITERALS) + "?)"),
                (4, lambda: "(?!" + r.choice(LITERALS) + ")"),
                (6, lambda: self.backref()),
                (4, lambda: r.choice(CLASSES)),
            ]
        else:
            weighted = [
                (30, lambda: r.choice(LITERALS)),
                (14, lambda: r.choice(CLASSES)),
                (7, lambda: r.choice(ASSERTIONS)),
                (4, lambda: "\\R"),
                (3, lambda: "()"),
                (5, lambda: self.backref()),
                (2, lambda: r.choice(FLAGS)),
            ]
        if depth > 0:
            weighted.append((30 if not self.zero_width_heavy else 36, lambda: self.group(depth)))
        return self.pick(weighted)

    def backref(self):
        r = self.rng
        if self.names and r.random() < 0.3:
            return "\\k<" + r.choice(self.names) + ">"
        return "\\" + str(r.choice([1, 1, 1, 2, 3]))

    def pattern(self):
        r = self.rng
        prefix = ""
        if r.random() < 0.25:
            prefix = r.choice(["(?i)", "(?iu)", "(?m)", "(?s)", "(?x)", "(?U)", "(?id)"])
        return prefix + self.alt(r.choice([1, 1, 2, 2]))


class PracticalGen:
    """Patterns like the ones people write for Spark: no empty groups, no repeats of
    zero-width things, no backreferences inside lookarounds, only bounded lookbehinds. The
    differences it finds are the ones worth fixing, where `Gen` also finds the exotic ones."""

    ASSERTS = ["^", "$", "\\b", "\\B", "\\A", "\\z", "\\Z"]

    def __init__(self, rng):
        self.rng = rng
        self.groups = 0
        self.names = []

    def quantifier(self, bounded):
        r = self.rng
        if bounded:
            q = r.choice(["?", "{2}", "{3}", "{0,2}", "{1,2}", "{2,3}"])
            return q
        q = r.choice(["?", "*", "+", "?", "*", "+", "{2}", "{3}", "{0,2}", "{1,2}", "{2,3}",
                      "{1,}", "{2,}", "{0,}"])
        return q + r.choice(["", "", "", "", "?", "+"])

    def piece(self, depth, look):
        r = self.rng
        text, zero_width = self.atom(depth, look)
        if not zero_width and r.random() < 0.35:
            text += self.quantifier(look == "behind")
        return text, zero_width

    def seq(self, depth, look):
        pieces = [self.piece(depth, look) for _ in range(self.rng.choice([1, 1, 2, 2, 3]))]
        return "".join(t for t, _ in pieces), all(z for _, z in pieces)

    def alt(self, depth, look):
        branches = [self.seq(depth, look) for _ in range(self.rng.choice([1, 1, 1, 1, 2, 2]))]
        return "|".join(t for t, _ in branches), all(z for _, z in branches)

    def group(self, depth, look):
        r = self.rng
        kinds = ["cap", "cap", "cap", "non", "non", "named", "atomic"]
        if look != "behind":
            kinds += ["ahead", "nahead"]
        if look is None:
            kinds += ["behind", "nbehind"]
        kind = r.choice(kinds)
        inner_look = {"ahead": "ahead", "nahead": "ahead", "behind": "behind",
                      "nbehind": "behind"}.get(kind, look)
        if inner_look == "behind" and look is None:
            # a lookbehind body is short and has no groups
            depth = 0
        if kind in ("cap", "named"):
            self.groups += 1
        prefix = {"cap": "(", "non": "(?:", "atomic": "(?>", "ahead": "(?=", "nahead": "(?!",
                  "behind": "(?<=", "nbehind": "(?<!"}.get(kind)
        if kind == "named":
            name = r.choice("nmp") + str(len(self.names))
            self.names.append(name)
            prefix = "(?<" + name + ">"
        body, zero_width = self.alt(depth - 1, inner_look)
        zero_width = zero_width or kind in ("ahead", "nahead", "behind", "nbehind")
        return prefix + body + ")", zero_width

    def atom(self, depth, look):
        r = self.rng
        weighted = [
            (30, lambda: (r.choice(LITERALS), False)),
            (14, lambda: (r.choice(CLASSES), False)),
            (7 if look is None else 0, lambda: (r.choice(self.ASSERTS), True)),
            (4 if look is None else 0, lambda: ("\\R", False)),
            (5 if look is None and self.groups else 0, lambda: (self.backref(), False)),
        ]
        if depth > 0:
            weighted.append((30 if look != "behind" else 0, lambda: self.group(depth, look)))
        return Gen.pick(self, [w for w in weighted if w[0] > 0])

    def backref(self):
        r = self.rng
        if self.names and r.random() < 0.3:
            return "\\k<" + r.choice(self.names) + ">"
        return "\\" + str(r.randint(1, self.groups))

    def pattern(self):
        r = self.rng
        prefix = ""
        if r.random() < 0.25:
            prefix = r.choice(["(?i)", "(?iu)", "(?m)", "(?s)", "(?U)", "(?id)"])
        return prefix + self.alt(r.choice([1, 1, 2, 2]), None)[0]


def make_inputs(rng, count=6):
    inputs = [""]
    while len(inputs) < count:
        n = rng.choice([1, 2, 3, 4, 5, 6])
        inputs.append("".join(rng.choice(INPUT_CHARS) for _ in range(n)))
    return inputs


def generate(seed, count, practical):
    rng = random.Random(seed)
    seen = set()
    cases = []
    while len(cases) < count:
        pattern = (PracticalGen if practical else Gen)(rng).pattern()
        if pattern in seen or len(pattern) > MAX_LENGTH:
            continue
        seen.add(pattern)
        cases.append((pattern, make_inputs(rng)))
    return cases


def write_cases(path, cases, title):
    with open(path, "w", encoding="utf-8") as f:
        f.write("## " + title + "\n")
        for pattern, inputs in cases:
            f.write("p: " + pattern + "\n")
            for i in inputs:
                f.write("i: " + i + "\n")


def find_java(explicit):
    if explicit:
        return explicit
    if os.environ.get("JAVA17"):
        return os.environ["JAVA17"]
    try:
        home = subprocess.run(["/usr/libexec/java_home", "-v", "17"], capture_output=True,
                              text=True, check=True).stdout.strip()
        return os.path.join(home, "bin", "java")
    except (OSError, subprocess.CalledProcessError):
        sys.exit("JDK 17 not found: pass --java PATH or set JAVA17")


def compare(java, workdir, name, cases, env_extra=None):
    """Returns the differing cases, as (kind, pattern, input or None), and the test output."""
    cases_file = os.path.join(workdir, name + "-cases.txt")
    expected = os.path.join(workdir, name + "-expected.txt")
    diffs = os.path.join(workdir, name + "-diffs.txt")
    write_cases(cases_file, cases, name)
    subprocess.run([java, os.path.join(HERE, "oracle", "Oracle.java"), cases_file, expected],
                   check=True)
    env = dict(os.environ, JAVA_REGEX_FUZZ_EXPECTED=expected, JAVA_REGEX_FUZZ_DIFFS=diffs)
    if os.path.exists(diffs):
        os.remove(diffs)
    run = subprocess.run(
        ["cargo", "test", "-q", "-p", "datafusion-spark", "--test", "java_regex", "fuzz"],
        cwd=ROOT, env=env, capture_output=True, text=True)
    if not os.path.exists(diffs):
        sys.exit("the test did not run:\n" + run.stdout + run.stderr)
    found = []
    kind = pattern = None
    with open(diffs, encoding="utf-8") as f:
        for line in f.read().split("\n"):
            if line.startswith("k: "):
                kind = line[3:]
            elif line.startswith("p: "):
                pattern = line[3:]
                if kind != "run":
                    found.append((kind, pattern, None))
            elif line.startswith("i: ") or line == "i:":
                found.append((kind, pattern, line[3:]))
    return found, run.stdout + run.stderr


def candidates(pattern):
    """Smaller patterns made by deleting a span, or by replacing a group with its body."""
    seen = {pattern}
    out = []

    def add(p):
        if p and p not in seen:
            seen.add(p)
            out.append(p)

    n = len(pattern)
    for length in (1, 2, 3, 4):
        for i in range(n - length + 1):
            add(pattern[:i] + pattern[i + length:])
    # unwrap a group: "(?:X)" or "(X)" etc. becomes "X"
    for m in re.finditer(r"\(", pattern):
        i = m.start()
        if i > 0 and pattern[i - 1] == "\\":
            continue
        depth = 0
        for j in range(i, n):
            c = pattern[j]
            if c == "\\":
                continue
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
                if depth == 0:
                    inner = pattern[i + 1:j]
                    inner = re.sub(r"^\?(<[A-Za-z0-9]+>|[:=!>]|<[=!])", "", inner)
                    add(pattern[:i] + inner + pattern[j + 1:])
                    add(pattern[:i] + pattern[j + 1:])
                    break
    return out


def shrink(java, workdir, found, limit, rounds=12):
    """Shrinks up to `limit` differing patterns, keeping the kind of difference. Each round
    tries every candidate for every pattern at once, so it costs one JVM run and one test
    run."""
    current = {}
    per_kind = {}
    for kind, pattern, i in found:
        if pattern in current or per_kind.get(kind, 0) >= limit:
            continue
        per_kind[kind] = per_kind.get(kind, 0) + 1
        current[pattern] = (kind, i)
    for round_number in range(rounds):
        batch = {}
        for pattern, (kind, i) in current.items():
            for c in candidates(pattern):
                batch.setdefault(c, []).append((pattern, kind, i))
        if not batch:
            break
        inputs = sorted(set(i for _, i in current.values() if i is not None))
        cases = [(c, inputs) for c in batch]
        still, _ = compare(java, workdir, "shrink%d" % round_number, cases)
        best = {}
        for kind, c, i in still:
            for original, original_kind, original_input in batch[c]:
                if kind == original_kind and (i is None or i == original_input):
                    if original not in best or len(c) < len(best[original][0]):
                        best[original] = (c, kind, original_input)
        if not best:
            break
        next_current = {}
        for pattern, (kind, i) in current.items():
            if pattern in best:
                c, kind, i = best[pattern]
                next_current[c] = (kind, i)
            else:
                next_current[pattern] = (kind, i)
        current = next_current
    return current


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--count", type=int, default=3000, help="patterns to generate")
    parser.add_argument("--java", help="path of the JDK 17 `java` binary")
    parser.add_argument("--exotic", action="store_true",
                        help="also generate empty groups, repeats of zero-width things, "
                             "backreferences in lookarounds and other exotic patterns")
    parser.add_argument("--no-shrink", action="store_true")
    parser.add_argument("--shrink-limit", type=int, default=25,
                        help="how many differing patterns of each kind to shrink")
    parser.add_argument("--keep", help="directory for the generated files")
    args = parser.parse_args()

    java = find_java(args.java)
    workdir = args.keep or tempfile.mkdtemp(prefix="java-regex-fuzz-")
    os.makedirs(workdir, exist_ok=True)
    cases = generate(args.seed, args.count, not args.exotic)
    found, output = compare(java, workdir, "fuzz-%d" % args.seed, cases)
    differing = len(set(p for _, p, _ in found))
    print("seed %d: %d patterns, %d differ (files in %s)" %
          (args.seed, len(cases), differing, workdir))
    kinds = {}
    for kind, pattern, _ in found:
        kinds.setdefault(kind, set()).add(pattern)
    for kind, patterns in sorted(kinds.items()):
        print("  %-7s %d patterns" % (kind, len(patterns)))
    if not found:
        return 0
    if args.no_shrink:
        print(output)
        return 1
    minimal = shrink(java, workdir, found, args.shrink_limit)
    print("\nShrunk cases, to paste into cases.txt:\n")
    order = ["panic", "reject", "accept", "run", "groups", "unsupported"]
    for pattern in sorted(minimal, key=lambda p: (order.index(minimal[p][0]), len(p), p)):
        kind, i = minimal[pattern]
        print("# " + {"run": "different matches", "accept": "Java rejects, we accept",
                      "reject": "Java accepts, we reject", "panic": "panic",
                      "groups": "same matches, different groups",
                      "unsupported": "Java accepts, we can't run it (Unsupported or Engine)"}[kind])
        print("p: " + pattern)
        if i is not None:
            print("i: " + i)
    return 1


if __name__ == "__main__":
    sys.exit(main())
