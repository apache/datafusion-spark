#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
# SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

"""Appends random character-class cases to cases.txt.

The classes are built from a small alphabet that exercises Java's class
grammar: ranges, nesting, negation, intersection, and literal metacharacters.
The output is deterministic, so rerunning it after deleting the generated
section reproduces the same cases.
"""
import random
import sys

MARKER = "## fuzz: character classes"
ALPHABET = ["a", "b", "c", "d", "-", "&", "&&", "[", "]", "^", "\\d", "\\w", "[^b]", "[a-c]", "x", " "]
INPUT = "abcd-&[]^1x _"


def main(path, count=400):
    random.seed(20261221)
    with open(path) as f:
        text = f.read()
    text = text.split("\n" + MARKER + "\n")[0].rstrip("\n") + "\n"
    seen = set()
    lines = ["", MARKER]
    while len(seen) < count:
        body = "".join(random.choice(ALPHABET) for _ in range(random.randint(1, 6)))
        pattern = "[" + body + "]"
        if random.random() < 0.15:
            pattern = "(?i)" + pattern
        if pattern in seen:
            continue
        seen.add(pattern)
        lines.append("p: " + pattern)
        lines.append("i: " + INPUT)
    with open(path, "w") as f:
        f.write(text + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "cases.txt")
