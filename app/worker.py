"""Find the right times for one subtitle file. Reads the request on stdin, writes one JSON line to stdout and exits.

The transcript is only a timing reference: it never leaves this process, and no subtitle text goes to stdout or stderr.
"""
import base64
import functools
import http.client
import json
import os
import re
import subprocess
import sys
import tempfile
import traceback
import urllib.request

import numpy as np

import srt
import timefit
from timefit import Unsure

MODELS = os.environ.get("MODELS", "")
LABSE = f"{MODELS}/LaBSE-836121a"
ASR_MODEL = f"{MODELS}/cohere-transcribe-2.0-Q8_0-c5ee570.gguf"
RATE = 16000
MIN_COVERAGE = .75  # of the audio; the lowest value measured on good transcripts is .92

TEXT_CODECS = {"subrip", "ass", "ssa", "mov_text", "webvtt"}
NOT_FULL = re.compile("forced|sign|song|karaoke|lyric|comment|wymuszon", re.I)
NOT_DIALOGUE = re.compile("comment|descri", re.I)

# Name in Sonarr and Radarr: (code for the model, language tags in video files)
LANGUAGES = {
    "English": ("en", ("eng",)),
    "French": ("fr", ("fre", "fra")),
    "German": ("de", ("ger", "deu")),
    "Italian": ("it", ("ita",)),
    "Spanish": ("es", ("spa",)),
    "Portuguese": ("pt", ("por",)),
    "Greek": ("el", ("gre", "ell")),
    "Dutch": ("nl", ("dut", "nld")),
    "Polish": ("pl", ("pol",)),
    "Chinese": ("zh", ("chi", "zho")),
    "Japanese": ("ja", ("jpn",)),
    "Korean": ("ko", ("kor",)),
    "Vietnamese": ("vi", ("vie",)),
    "Arabic": ("ar", ("ara",)),
}


def tag(stream, name):
    return stream.get("tags", {}).get(name, "")


def flagged(stream, *names):
    return any(stream.get("disposition", {}).get(name) for name in names)


def read_streams(video):
    result = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-of", "json", video],
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
    if result.returncode:
        raise Unsure("ffprobe cannot read the video")
    return json.loads(result.stdout)["streams"]


def read_cues(raw):
    return [(start / 1000, end / 1000, text) for start, end, text in srt.parse(raw)]


def text_tracks(streams):
    """Return the subtitle streams that can hold the full dialogue as text."""
    return [stream for stream in streams
            if stream.get("codec_type") == "subtitle" and stream.get("codec_name") in TEXT_CODECS
            and not flagged(stream, "forced", "comment") and not NOT_FULL.search(tag(stream, "title"))]


def embedded_reference(video, streams, sub):
    """Return (cues, source) of the fullest embedded text track, or None when there is no full one."""
    tracks = text_tracks(streams)
    if not tracks:
        return None
    with tempfile.TemporaryDirectory() as directory:
        paths = [f"{directory}/{track['index']}.srt" for track in tracks]
        command = ["ffmpeg", "-v", "error", "-i", video]
        for track, path in zip(tracks, paths):
            command += ["-map", f"0:{track['index']}", "-c:s", "srt", path]
        if subprocess.run(command, stdin=subprocess.DEVNULL).returncode:
            raise Unsure("ffmpeg cannot read the embedded subtitles")
        found = []
        for path in paths:
            with open(path, "rb") as file:
                found.append(read_cues(file.read()))
    lines = [timefit.units(cues)[1] for cues in found]
    best = lines.index(max(lines))
    if lines[best] < timefit.units(sub)[1] / 2:
        return None
    track = tracks[best]
    return found[best], f"embedded track {track['index']} ({tag(track, 'language') or 'und'})"


def original_language(video):
    """Return the name of the language that Sonarr or Radarr gives for the video."""
    failed = ""
    for name, port, kind in (("sonarr", 8989, "series"), ("radarr", 7878, "movie")):
        url = os.environ.get(f"{name.upper()}_URL", f"http://{name}:{port}").rstrip("/")
        request = urllib.request.Request(f"{url}/api/v3/{kind}",
                                         headers={"X-Api-Key": os.environ.get(f"{name.upper()}_API_KEY", "")})
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                items = json.load(response)
        except (OSError, ValueError, http.client.HTTPException) as e:  # the other one may still know the video
            failed += f"; {name.capitalize()} failed: {e or type(e).__name__}"
            continue
        for item in items:
            if video.startswith(item["path"].rstrip("/") + "/"):
                return item["originalLanguage"]["name"].split(" (")[0]
    raise Unsure("Sonarr and Radarr do not know the original language of this video" + failed)


def audio_track(streams, tags):
    """Return the index of the audio stream with the original dialogue."""
    tracks = [stream for stream in streams
              if stream.get("codec_type") == "audio" and not flagged(stream, "comment", "visual_impaired")
              and not NOT_DIALOGUE.search(tag(stream, "title"))]
    for track in tracks:
        if tag(track, "language") in tags:
            return track["index"]
    if len(tracks) == 1 and tag(tracks[0], "language") in ("", "und"):
        return tracks[0]["index"]
    raise Unsure("no audio track is marked as the original language")


def read_audio(video, index):
    # Raw PCM has no timestamps: fill a late start and holes with silence, or every later word is too early.
    command = ["ffmpeg", "-v", "error", "-i", video, "-map", f"0:{index}",
               "-af", "aresample=async=1:first_pts=0", "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"]
    result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
    if result.returncode:
        raise Unsure("ffmpeg cannot read the audio")
    return np.frombuffer(result.stdout, np.float32)


def cues_of(words):
    """Join words into cues that end at a pause, at the end of a sentence or after about 70 characters."""
    groups = []
    for word in words:
        group = groups[-1] if groups else None
        if (not group or word.t0_ms - group[-1].t1_ms > 700 or len(" ".join(w.text for w in group)) > 70
                or re.search(r"[.?!。？！]\s*$", group[-1].text)):
            groups.append([word])
        else:
            group.append(word)
    return [(group[0].t0_ms / 1000, group[-1].t1_ms / 1000, " ".join(word.text.strip() for word in group))
            for group in groups]


def transcribe(video, streams):
    """Return the dialogue in the original language as cues."""
    language = original_language(video)
    if language not in LANGUAGES:
        raise Unsure(f"the speech model does not know the original language, {language}")
    code, tags = LANGUAGES[language]
    pcm = read_audio(video, audio_track(streams, tags))

    import transcribe_cpp as T
    with T.Model(ASR_MODEL, backend="vulkan") as model, model.session() as session:
        try:
            result = session.run(pcm, language=code, timestamps="word")
        except T.OutputTruncated as e:  # may be incomplete: the coverage check below decides
            result = e.partial_result
    seconds = len(pcm) / RATE
    del pcm  # up to 1 GB, and the embedding needs the memory
    if result is None:
        raise Unsure("the transcription stopped and kept no text")
    if not result.words:
        raise Unsure("the transcript is empty")
    end = result.words[-1].t1_ms / 1000
    if end < MIN_COVERAGE * seconds:
        raise Unsure(f"the transcript covers only {end / seconds:.0%} of the audio")
    return cues_of(result.words)


@functools.cache
def labse():
    """Load LaBSE once per job. The ONNX file holds only the transformer; the dense layer comes on top of it."""
    import onnxruntime
    from safetensors.numpy import load_file
    from tokenizers import Padding, Tokenizer, Truncation

    tokenizer = Tokenizer.from_file(f"{LABSE}/tokenizer.json")
    tokenizer.truncation = Truncation(max_length=64)
    tokenizer.padding = Padding(pad_id=0, pad_token="[PAD]")
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 2  # the CPU limit of the container
    session = onnxruntime.InferenceSession(f"{LABSE}/model.onnx", options, providers=["CPUExecutionProvider"])
    return tokenizer.compile(), session, load_file(f"{LABSE}/dense.safetensors")


def embed(texts):
    """Return one normalised LaBSE vector per text."""
    tokenizer, session, dense = labse()
    unique = sorted(set(texts), key=len)  # texts of similar length need little padding
    vectors = {}
    for i in range(0, len(unique), 64):
        batch = unique[i:i + 64]
        encoded = tokenizer.encode_batch(batch)
        hidden, = session.run(["last_hidden_state"], {
            "input_ids": np.array([e.ids for e in encoded], np.int64),
            "attention_mask": np.array([e.attention_mask for e in encoded], np.int64),
            "token_type_ids": np.array([e.type_ids for e in encoded], np.int64)})
        rows = np.tanh(hidden[:, 0] @ dense["linear.weight"].T + dense["linear.bias"])
        vectors.update(zip(batch, rows / np.linalg.norm(rows, axis=1, keepdims=True)))
    return np.array([vectors[text] for text in texts])


def work(request):
    cues = read_cues(base64.b64decode(request["subtitle"]))
    video = request["video"]
    if not os.path.isabs(video) or not os.path.isfile(video):  # it becomes an argument of ffmpeg
        raise Unsure("the video is not an absolute path to a file")
    order = sorted(range(len(cues)), key=lambda i: cues[i][0])
    sub = [cues[i] for i in order]

    streams = read_streams(video)
    found = None if request.get("no_embedded") else embedded_reference(video, streams, sub)
    ref, source = found or (transcribe(video, streams), "transcript")
    fitted, info = timefit.retime(sorted(ref, key=lambda cue: cue[0]), sub, embed)

    times = [None] * len(cues)
    for i, (start, end) in zip(order, fitted):
        times[i] = (round(start * 1000), round(end * 1000))
    return {"times": times, **info, "source": source}


def main():
    try:
        result = work(json.load(sys.stdin.buffer))
    except Unsure as e:
        result = {"why": str(e)}
    except Exception as e:
        traceback.print_exc()
        result = {"why": f"{type(e).__name__}: {e}"}
    print(json.dumps(result))


if __name__ == "__main__":
    main()
