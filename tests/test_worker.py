import base64
import contextlib
import io
import json
import re
import sys
import types
import unittest
import urllib.error
from unittest import mock

import numpy as np

import srt
import test_timefit
import timefit
import worker

MARKER = "zzmarker"
SHIFT = 7.3
AUDIO_SECONDS = 1700
SERIES = {"path": "/media/Series/Show/", "originalLanguage": {"name": "English"}}


def stream(index, kind, codec="", language=None, title=None, **disposition):
    tags = {key: value for key, value in (("language", language), ("title", title)) if value}
    return {"index": index, "codec_type": kind, "codec_name": codec, "disposition": disposition, "tags": tags}


def audio(index, language=None, title=None, **disposition):
    return stream(index, "audio", "aac", language, title, **disposition)


def to_srt(cues):
    cues = [(round(start * 1000), round(end * 1000), text) for start, end, text in cues]
    raw = "".join(f"{i}\n00:00:00,000 --> 00:00:00,000\n{text}\n\n" for i, (_, _, text) in enumerate(cues, 1))
    return srt.splice(raw.encode(), [cue[:2] for cue in cues])


def to_words(cues):
    """What the speech model would return: every word with its times, and the marker word in every line."""
    out = []
    for start, end, text in cues:
        texts = (text + f" {MARKER}.").split()
        step = (end - start) / len(texts)
        out += [types.SimpleNamespace(text=word, t0_ms=round((start + i * step) * 1000),
                                      t1_ms=round((start + (i + 1) * step) * 1000)) for i, word in enumerate(texts)]
    return out


class Truncated(Exception):
    partial_result = None


class Job(unittest.TestCase):
    """Runs the worker with ffprobe, ffmpeg, Sonarr, Radarr, the speech model and the embedding faked."""

    def setUp(self):
        self.dialogue = test_timefit.dialogue(1)
        self.subtitle = to_srt(test_timefit.damaged(self.dialogue, lambda t: t + SHIFT))
        self.streams = [stream(0, "video", "h264"), audio(1, "eng")]
        self.packets = []  # what ffprobe says about the first packet of the audio track
        self.items = {"sonarr": [SERIES], "radarr": []}
        self.words, self.error = to_words(self.dialogue), None
        self.commands = []

        session = mock.MagicMock()
        session.__enter__.return_value.run.side_effect = self.speech_model
        model = mock.MagicMock()
        model.__enter__.return_value.session.return_value = session
        self.run_speech = session.__enter__.return_value.run
        fake = types.SimpleNamespace(Model=mock.Mock(return_value=model), OutputTruncated=Truncated)
        self.read_audio = mock.Mock(side_effect=lambda *_: np.zeros(AUDIO_SECONDS * worker.RATE, np.float32))
        for patch in (mock.patch.dict(sys.modules, transcribe_cpp=fake),
                      mock.patch.object(worker.subprocess, "run", self.command),
                      mock.patch.object(worker.urllib.request, "urlopen", self.api),
                      mock.patch.object(worker.os.path, "isfile", return_value=True),
                      mock.patch.object(worker, "read_audio", self.read_audio),
                      mock.patch.object(worker, "embed", test_timefit.embed)):
            patch.start()
            self.addCleanup(patch.stop)

    def command(self, command, **_):
        self.commands.append(command[0])
        return types.SimpleNamespace(returncode=0, stdout=json.dumps(
            {"packets": self.packets} if "-read_intervals" in command else {"streams": self.streams}).encode())

    def api(self, request, timeout):
        items = self.items["sonarr" if "sonarr" in request.full_url else "radarr"]
        if isinstance(items, Exception):
            raise items
        return io.BytesIO(json.dumps(items).encode())

    def speech_model(self, pcm, **_):
        if self.error:
            raise self.error
        return types.SimpleNamespace(words=self.words)

    def run_worker(self, **request):
        body = {"video": "/media/Series/Show/e1.mkv", "subtitle": base64.b64encode(self.subtitle).decode(), **request}
        stdin = types.SimpleNamespace(buffer=io.BytesIO(json.dumps(body).encode()))
        out, self.stderr = io.StringIO(), io.StringIO()
        with mock.patch.object(sys, "stdin", stdin), contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(self.stderr):
            try:
                worker.main()
                self.code = 0
            except SystemExit as e:
                self.code = e.code
        self.assertEqual(out.getvalue().count("\n"), 1)
        self.assertNotIn(MARKER, out.getvalue() + self.stderr.getvalue())
        return json.loads(out.getvalue())

    def assert_restored(self, result):
        self.assertEqual(set(result), {"times", "offset_ms", "ratio", "parts", "pairs", "share"})
        self.assertTrue(all(type(ms) is int for pair in result["times"] for ms in pair))
        error = [abs(new[0] / 1000 - cue[0]) for new, cue in zip(result["times"], self.dialogue, strict=True)]
        self.assertGreaterEqual(np.mean(np.array(error) < .5), .95)

    def assert_refused(self, result, reason, warning=False):
        self.assertEqual(list(result), ["why"])
        self.assertEqual(self.code, 2 if warning else 0)
        self.assertRegex(result["why"], reason)


class BadRequest(Job):
    def test_malformed_stamp_is_refused_before_ffprobe(self):
        self.subtitle += b"401\n00:59:02 --> 00:59:04\nx\n"
        self.assert_refused(self.run_worker(), "^invalid timestamps: 1$", warning=True)
        self.assertEqual(self.stderr.getvalue(), "")
        self.assertEqual(self.commands, [])

    def test_unexpected_error_ends_with_a_trace_and_exit_code_1(self):
        with mock.patch.object(worker, "work", side_effect=KeyError("x")):
            self.run_worker()
        self.assertEqual(self.code, 1)
        self.assertIn("Traceback", self.stderr.getvalue())

    def test_video_must_be_an_absolute_path_to_a_file(self):
        self.assert_refused(self.run_worker(video="-i.mkv"), "video not found: -i.mkv", warning=True)
        with mock.patch.object(worker.os.path, "isfile", return_value=False):
            self.assert_refused(self.run_worker(), "video not found", warning=True)
        self.assertEqual(self.commands, [])


class Transcription(Job):
    def test_transcript_is_the_reference_and_stays_inside(self):
        self.assert_restored(self.run_worker())  # run_worker checks that the marker word is not in the output
        self.assertEqual(self.run_speech.call_args.kwargs, {"language": "en", "timestamps": "word"})

    def test_times_come_back_in_file_order(self):
        self.dialogue[10], self.dialogue[300] = self.dialogue[300], self.dialogue[10]
        self.subtitle = to_srt(test_timefit.damaged(self.dialogue, lambda t: t + SHIFT))
        self.assert_restored(self.run_worker())

    def test_transcript_that_does_not_match_is_refused(self):
        self.words = to_words(test_timefit.dialogue(2))
        self.assert_refused(self.run_worker(), "too few matches")

    def test_good_subtitle_stays_as_it_is(self):
        self.subtitle = to_srt(self.dialogue)
        self.streams.append(stream(2, "subtitle", "subrip", "eng"))  # embedded tracks are not a reference
        self.assert_refused(self.run_worker(), "no improvement")
        self.assertEqual(set(self.commands), {"ffprobe"})

    def test_late_audio_moves_the_words(self):
        self.streams[0]["start_time"], self.streams[1]["start_time"] = "0.500000", "2.500000"
        self.assertAlmostEqual(self.run_worker()["offset_ms"], round((2 - SHIFT) * 1000), delta=20)

    def test_audio_that_starts_after_the_probe_window_moves_the_words(self):
        self.streams[0]["start_time"] = self.streams[1]["start_time"] = "1.400000"  # filled in by ffprobe, not measured
        self.packets = [{"pts_time": "3.400000"}]
        self.assertAlmostEqual(self.run_worker()["offset_ms"], round((2 - SHIFT) * 1000), delta=20)

    def test_late_start(self):
        late, unknown = {**audio(1), "start_time": "2.500000"}, audio(2)
        video = {**stream(0, "video"), "start_time": "0.500000"}
        early = {**stream(3, "subtitle"), "start_time": "0.000000"}
        self.assertEqual(worker.late_start("/v.mkv", [video, late, early], 1), 2)
        self.assertEqual(worker.late_start("/v.mkv", [video, late, unknown], 1), 2.5)
        self.assertEqual(worker.late_start("/v.mkv", [video, late, unknown], 2), 0)
        self.packets = [{}]  # a packet without a time
        self.assertEqual(worker.late_start("/v.mkv", [video, late], 1), 2)
        self.packets = [{"pts_time": "2.479000"}]  # samples that the decoder drops
        self.assertEqual(worker.late_start("/v.mkv", [video, late], 1), 2)

    def test_original_language_is_picked_over_the_first_track(self):
        self.streams[1:] = [audio(1, "rus", default=1), audio(2, "eng", "Commentary"), audio(3, "eng")]
        self.assert_restored(self.run_worker())
        self.read_audio.assert_called_once_with("/media/Series/Show/e1.mkv", 3)

    def test_film_language_comes_from_radarr(self):
        self.items = {"sonarr": [{**SERIES, "path": "/media/Series/Sho"}],
                      "radarr": [{**SERIES, "originalLanguage": {"name": "Portuguese (Brazil)"}}]}
        self.assertEqual(worker.original_language("/media/Series/Show/e1.mkv"), "Portuguese")

    def test_one_app_is_enough(self):
        self.items = {"sonarr": urllib.error.URLError("refused"), "radarr": [SERIES]}
        self.assertEqual(worker.original_language("/media/Series/Show/e1.mkv"), "English")
        self.items["radarr"] = []
        self.assert_refused(self.run_worker(), "sonarr: .*refused", warning=True)

    def test_unknown_video_and_language_are_refused_before_audio_is_read(self):
        self.items["sonarr"] = [{**SERIES, "originalLanguage": {"name": "Russian"}}]
        self.assert_refused(self.run_worker(), "Russian")
        self.items["sonarr"] = []
        self.assert_refused(self.run_worker(), "original language unknown", warning=True)
        self.read_audio.assert_not_called()

    def test_audio_track(self):
        russian, english = audio(1, "rus"), audio(2, "eng")
        described = [audio(3, "eng", visual_impaired=1), audio(4, "eng", "Audio Description"), audio(5, comment=1)]
        self.assertEqual(worker.audio_track([russian, *described, english], ("eng",)), 2)
        self.assertEqual(worker.audio_track([*described, audio(6)], ("eng",)), 6)
        self.assertEqual(worker.audio_track([audio(6, "und")], ("eng",)), 6)
        for streams in ([russian], [russian, *described], [audio(6), audio(7)], []):
            with self.subTest(streams), self.assertRaises(timefit.Unsure):
                worker.audio_track(streams, ("eng",))

    def test_truncated_output_uses_the_partial_result(self):
        self.error = Truncated()
        self.error.partial_result = types.SimpleNamespace(words=self.words)
        self.assert_restored(self.run_worker())

    def test_truncated_output_without_a_result_is_refused(self):
        self.error = Truncated()
        self.assert_refused(self.run_worker(), "^transcription aborted$", warning=True)

    def test_incomplete_transcript_is_refused(self):
        self.words = [word for word in self.words if word.t1_ms < AUDIO_SECONDS * 500]
        self.assert_refused(self.run_worker(), "transcript")
        self.words = []
        self.assert_refused(self.run_worker(), "transcript")

    def test_cues_of(self):
        def words(*items):
            return [(start / 1000, end / 1000, text) for start, end, text in items]

        self.assertEqual(
            worker.cues_of(words((0, 100, "One"), (100, 200, "two."), (250, 300, "Three"), (1100, 1200, "four"),
                                 (1200, 1300, "五。"), (1300, 1400, "six"))),
            [(0, .2, "One two."), (.25, .3, "Three"), (1.1, 1.3, "four 五。"), (1.3, 1.4, "six")])
        long = worker.cues_of(words(*((i * 100, i * 100 + 100, "abcdefghi") for i in range(20))))
        self.assertEqual([len(re.findall("abc", cue[2])) for cue in long], [8, 8, 4])


class Audio(unittest.TestCase):
    def test_ffmpeg_does_not_pad_the_start(self):  # with first_pts it would do so again at every format change
        done = types.SimpleNamespace(returncode=0, stdout=np.zeros(3, np.float32).tobytes())
        with mock.patch.object(worker.subprocess, "run", return_value=done) as run:
            self.assertEqual(len(worker.read_audio("/v.mkv", 1)), 3)
        command = run.call_args.args[0]
        self.assertEqual(command[command.index("-af") + 1], "aresample=async=1")


if __name__ == "__main__":
    unittest.main()
