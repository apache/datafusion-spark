// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

// Runs the patterns of benches/java_regex.rs on the same rows with java.util.regex, to compare
// with `cargo bench -p datafusion-spark --bench java_regex`. Each time is the best of several runs over all
// rows, after warming up the JIT.
//
// Usage: java crates/spark/benches/java/JavaRegexBench.java

import java.util.ArrayList;
import java.util.List;
import java.util.function.LongSupplier;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

public class JavaRegexBench {
    private static final int ROWS = 20_000;

    private static final String[][] PATTERNS = {
        {"literal", "failed"},
        {"digits", "\\d+"},
        {"date groups", "(\\d{4})-(\\d{2})-(\\d{2})"},
        {"email anchored", "^[a-z0-9._%+-]+@[a-z0-9.-]+\\.[a-z]{2,}$"},
        {"url host", "^https?://([^/]+)"},
        {"word boundary", "\\bfoo\\b"},
        {"case-insensitive", "(?i)error|warn"},
        {"csv field", "[^,]+"},
        {"contains", ".*timeout.*"},
        {"whitespace", "\\s+"},
    };

    // the generator of java_regex.rs
    private static long state = 42;

    private static long next(long n) {
        state = state * 6364136223846793005L + 1442695040888963407L;
        return (state >>> 33) % n;
    }

    private static String pick(String[] items) {
        return items[(int) next(items.length)];
    }

    private static List<String> rows() {
        String[] words = {
            "error", "warn", "info", "user", "login", "failed", "request", "GET", "POST",
            "timeout", "Foo", "foo", "bar", "café", "naïve", "données",
        };
        List<String> rows = new ArrayList<>();
        for (int i = 0; i < ROWS; i++) {
            long kind = next(10);
            long year = 2000 + next(27);
            long month = 1 + next(12);
            long day = 1 + next(28);
            long count = 3 + next(6);
            List<String> text = new ArrayList<>();
            for (long j = 0; j < count; j++) {
                text.add(pick(words));
            }
            String joined = String.join(" ", text);
            if (kind < 3) {
                String level = pick(new String[] {"ERROR", "WARN", "INFO"});
                long id = next(1_000_000);
                rows.add(String.format("%d-%02d-%02d %s %s id=%d", year, month, day, level, joined, id));
            } else if (kind < 5) {
                long user = next(9999);
                String domain = pick(new String[] {"example", "mail", "corp"});
                String tld = pick(new String[] {"com", "org", "io"});
                rows.add("user" + user + "@" + domain + "." + tld);
            } else if (kind < 7) {
                String sub = pick(new String[] {"www.", "api.", ""});
                String site = pick(new String[] {"site", "shop", "data"});
                String path = pick(new String[] {"a", "b", "c"});
                long page = next(999);
                rows.add("https://" + sub + site + ".com/" + path + "/" + page + "?q=" + joined);
            } else {
                rows.add(joined.replace(' ', ','));
            }
        }
        return rows;
    }

    /// The best time of `runs` runs, in microseconds.
    private static double best(int runs, LongSupplier job) {
        double best = Double.MAX_VALUE;
        for (int i = 0; i < runs; i++) {
            long start = System.nanoTime();
            job.getAsLong();
            best = Math.min(best, (System.nanoTime() - start) / 1e3);
        }
        return best;
    }

    public static void main(String[] args) {
        List<String> rows = rows();
        System.out.printf("%-18s %12s %12s %12s%n", "pattern", "compile µs", "rlike µs", "extract µs");
        for (String[] p : PATTERNS) {
            Pattern pattern = Pattern.compile(p[1]);
            LongSupplier rlike = () -> {
                long n = 0;
                for (String r : rows) {
                    if (pattern.matcher(r).find()) {
                        n++;
                    }
                }
                return n;
            };
            LongSupplier extract = () -> {
                long n = 0;
                for (String r : rows) {
                    Matcher m = pattern.matcher(r);
                    while (m.find()) {
                        for (int g = 0; g <= m.groupCount(); g++) {
                            n += m.start(g);
                        }
                    }
                }
                return n;
            };
            // warm up the JIT
            best(20, rlike);
            best(20, extract);
            double compile = best(10_000, () -> Pattern.compile(p[1]).flags());
            System.out.printf("%-18s %12.2f %12.0f %12.0f%n", p[0], compile, best(20, rlike), best(20, extract));
        }
    }
}
