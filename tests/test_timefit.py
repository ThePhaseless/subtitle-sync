import functools
import random
import re
import unittest

import numpy as np

import srt
import timefit

LINES = 400


def dialogue(seed):
    """Synthetic cues (start_s, end_s, text) made of invented words."""
    rng = random.Random(seed)
    words = ["".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=5)) for _ in range(600)]
    cues, t = [], 5.0
    for _ in range(LINES):
        length = rng.uniform(1, 3)
        cues.append((t, t + length, " ".join(rng.choices(words, k=rng.randint(4, 8)))))
        t += length + rng.uniform(0.2, 5)
    return cues


@functools.cache
def word_vector(word):
    return np.random.default_rng(list(word.encode())).normal(size=512)


def embed(texts):
    """Normalised sum of one fixed random vector per word."""
    rows = [np.sum([word_vector(word) for word in text.split()], axis=0) for text in texts]
    return np.array([row / np.linalg.norm(row) for row in rows], dtype=np.float32)


def damaged(cues, warp):
    return [(warp(start), warp(end), text) for start, end, text in cues]


class Retime(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = dialogue(1)
        cls.middle = cls.ref[LINES // 2][0] - 0.05

    def assert_restored(self, sub, ref=None):
        ref = ref or self.ref
        times, info = timefit.retime(ref, sub, embed)
        self.assertEqual(len(times), len(sub))
        error = np.abs([new[0] - cue[0] for new, cue in zip(times, ref)])
        self.assertGreaterEqual(np.mean(error < 0.5), 0.95)
        for start, end in times:
            self.assertGreater(round(end * 1000), round(start * 1000))
        return times, info

    def test_constant_shift(self):
        times, info = self.assert_restored(damaged(self.ref, lambda t: t + 7.3))
        self.assertEqual((info["parts"], info["ratio"]), (1, 1.0))
        self.assertAlmostEqual(info["offset_ms"], -7300, delta=20)
        self.assertGreater(info["pairs"], 200)
        self.assertGreater(info["share"], 0.5)
        for (start, end), cue in zip(times, self.ref):
            self.assertAlmostEqual(end - start, cue[1] - cue[0], delta=0.002)

    def test_film_speed(self):
        _, info = self.assert_restored(damaged(self.ref, lambda t: t * 25 / 23.976))
        # 24/25 fits 60 s windows as well as 23.976/25; the pieces take up the rest.
        self.assertAlmostEqual(info["ratio"], 23.976 / 25, delta=0.002)

    def test_cut_with_drift(self):
        warp = lambda t: t * (1 + 10 / 3600) + (20 if t > self.middle else 0)
        _, info = self.assert_restored(damaged(self.ref, warp))
        self.assertGreaterEqual(info["parts"], 2)

    def test_lines_that_land_on_the_same_time_keep_their_length(self):
        ref = list(self.ref)
        i = LINES // 2
        ref[i] = (ref[i - 1][0], ref[i - 1][0] + 2, ref[i][2])
        sub = ref[:i] + damaged(ref[i:], lambda t: t + 20)
        self.assert_restored(sub, ref)

    def test_end_is_capped_at_the_next_start(self):
        # At 1.25 times the length these cues do not overlap; at the right speed 3.6 s no longer fits in 3 s.
        ref = [(3.0 * i, 3.0 * i + 2.9, cue[2]) for i, cue in enumerate(self.ref)]
        sub = [(start * 1.25, start * 1.25 + 3.6, text) for start, _, text in ref]
        times, _ = timefit.retime(ref, sub, embed)
        self.assertTrue(all(a[1] <= b[0] for a, b in zip(times, times[1:])))

    def test_unrelated_dialogue_is_refused(self):
        with self.assertRaises(timefit.Unsure):
            timefit.retime(self.ref, dialogue(2), embed)

    def test_ten_cues_are_refused(self):
        with self.assertRaisesRegex(timefit.Unsure, "too few matches"):
            timefit.retime(self.ref, self.ref[:10], embed)

    def test_fragment_is_refused(self):
        with self.assertRaisesRegex(timefit.Unsure, "fragment"):
            timefit.retime(self.ref, self.ref[:100], embed)

    def test_small_share_is_refused(self):
        other = [(start + 1, end + 1, text) for start, end, text in dialogue(2) + dialogue(3)]
        sub = sorted(self.ref[::16] + other)
        with self.assertRaisesRegex(timefit.Unsure, "low agreement: .*% of lines"):
            timefit.retime(self.ref, sub, embed)

    def test_section_with_too_few_pairs_for_its_own_piece_is_refused(self):
        ref, other = self.ref[:45], dialogue(2)
        # A cut every 13 lines, and only 6 of those lines match: a piece needs at least 6 pairs.
        sub = [(start + 7 * (i // 13), end + 7 * (i // 13), text if i % 13 < 6 else other[i][2])
               for i, (start, end, text) in enumerate(ref)]
        with self.assertRaisesRegex(timefit.Unsure, "low agreement: .* of .* matches"):
            timefit.retime(ref, sub, embed)

    def test_no_usable_text_is_refused(self):
        silent = [(start, end, "") for start, end, _ in self.ref]
        for ref, sub in ((self.ref, silent), (silent, self.ref), (self.ref, []), ([], self.ref)):
            with self.assertRaisesRegex(timefit.Unsure, "no usable lines"):
                timefit.retime(ref, sub, embed)

    def cut_every(self, lines):
        return [(start + 5 * (i // lines), end + 5 * (i // lines), text)
                for i, (start, end, text) in enumerate(self.ref)]

    def test_seven_jumps_are_accepted(self):
        _, info = self.assert_restored(self.cut_every(50))
        self.assertEqual(info["parts"], 8)

    def test_more_than_seven_jumps_are_refused(self):
        with self.assertRaisesRegex(timefit.Unsure, "too many jumps: 9"):
            timefit.retime(self.ref, self.cut_every(40), embed)

    def test_changed_order_is_refused(self):
        i = LINES // 2
        sub = self.ref[:i] + damaged(self.ref[i:], lambda t: t + 30)
        # Lines the reference lacks, inside the extra 30 s: no time map can place them in order.
        extra = [(self.ref[i][0] + 2 * k, self.ref[i][0] + 2 * k + 1, "") for k in range(1, 14)]
        with self.assertRaisesRegex(timefit.Unsure, "order"):
            timefit.retime(self.ref, sorted(sub + extra), embed)

    def test_cut_with_fewer_than_two_lines_around_it(self):
        before, after = (0, 10, 0.0, 0.0), (10, 20, 0.0, 5.0)
        for starts in ([], [50.0]):
            cut = timefit.cut_time(np.array(starts), np.array([50.0]), before, after, 52.5)
            self.assertEqual(cut, 52.5)


class Check(unittest.TestCase):
    speech = [cue[:2] for cue in dialogue(1)]

    def moved(self, shift):
        return [(start + shift(start), end + shift(start)) for start, end in self.speech]

    def test_repair_is_accepted(self):
        for name, old in {"shift": self.moved(lambda t: 2), "before zero": self.moved(lambda t: -20),
                          "cut": self.moved(lambda t: 4 if t > 900 else 0)}.items():
            with self.subTest(name):
                timefit.check(self.speech, old, self.speech)
        timefit.check(self.speech[:40], self.moved(lambda t: 2)[:40], self.speech[:40])  # shorter than one section

    def test_no_clear_gain_is_refused(self):
        late = self.moved(lambda t: 2)
        for name, old, new in (("same", self.speech, self.speech), ("worse", self.speech, late),
                               ("still wrong", late, self.moved(lambda t: 2.01)), ("no speech", late, late)):
            with self.subTest(name), self.assertRaisesRegex(timefit.Unsure, "no improvement"):
                timefit.check([(0, 1)] if name == "no speech" else self.speech, old, new)

    def test_one_worse_section_is_refused(self):
        end = self.speech[-1][1]
        for name, first, last in (("start", 0, 300), ("middle", 700, 1000), ("end", end - 300, end)):
            with self.subTest(name), self.assertRaisesRegex(timefit.Unsure, "section regression"):
                timefit.check(self.speech, self.moved(lambda t: 0 if first <= t <= last else 2),
                              self.moved(lambda t: 4 if first <= t <= last else 0))


STAMP = re.compile(rb"\d+:\d\d:\d\d[,.]\d{1,3}")

FIXTURES = {
    "crlf, bom, tags": "\ufeff1\r\n00:00:01,000 --> 00:00:02,500\r\n<i>Zażółć gęślą</i>\r\n- jaźń\r\n\r\n"
                       "2\r\n00:00:03,000 --> 00:00:04,000 X1:10 X2:20\r\n42\r\n\r\n".encode(),
    "cp1250": "1\n00:00:01,000 --> 00:00:02,500\nZażółć gęślą jaźń\n\n"
              "2\n00:00:03,000 --> 00:00:04,000\n42\n".encode("cp1250"),
    "dots, short stamps, no blank lines": b"1\n0:00:01.0  -->\t0:00:02.50\nfirst\n2\n00:00:03.000-->00:00:04.000\n42",
}


class Srt(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(srt.parse(FIXTURES["crlf, bom, tags"]),
                         [(1000, 2500, "<i>Zażółć gęślą</i>\n- jaźń"), (3000, 4000, "42")])
        self.assertEqual(srt.parse(FIXTURES["cp1250"]),
                         [(1000, 2500, "Zażółć gęślą jaźń"), (3000, 4000, "42")])
        self.assertEqual([cue[2] for cue in srt.parse(FIXTURES["dots, short stamps, no blank lines"])],
                         ["first", "42"])

    def test_number_line_is_kept_and_index_is_not(self):
        raw = b"1\n00:00:01,000 --> 00:00:02,000\n42\n\n2\n00:00:03,000 --> 00:00:04,000\n\n3\n" \
              b"00:00:05,000 --> 00:00:06,000\nend\n"
        self.assertEqual([cue[2] for cue in srt.parse(raw)], ["42", "", "end"])

    def test_output_text_equals_input_text(self):
        for name, raw in FIXTURES.items():
            with self.subTest(name):
                out = srt.splice(raw, [(-20, 3661001), (3662000, 360000000)])
                self.assertEqual(STAMP.sub(b"", out), STAMP.sub(b"", raw))
                self.assertEqual([cue[:2] for cue in srt.parse(out)], [(0, 3661001), (3662000, 360000000)])

    def test_splice_keeps_the_separator(self):
        out = srt.splice(b"1\n00:00:01.000 --> 00:00:02,000\nx\n", [(5, 62003)])
        self.assertEqual(out, b"1\n00:00:00.005 --> 00:01:02,003\nx\n")

    def test_splice_with_a_wrong_number_of_times(self):
        for times in ([], [(0, 1)], [(0, 1)] * 3):
            with self.assertRaises(ValueError):
                srt.splice(FIXTURES["cp1250"], times)

    def test_malformed_stamp_is_refused(self):
        good = b"1\n00:00:01,000 --> 00:00:02,000\na\n\n2\n%s\nb\n\n3\n00:02:00,000 --> 00:02:01,000\nc\n"
        for stamp in (b"00:01:02 --> 00:01:04", b"00:01:02:500 --> 00:01:04:000", b"00:01:02,500 --> 00:01:04,0000"):
            with self.subTest(stamp), self.assertRaisesRegex(ValueError, "invalid timestamps: 1"):
                srt.parse(good % stamp)


if __name__ == "__main__":
    unittest.main()
