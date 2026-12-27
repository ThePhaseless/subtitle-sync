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


class BadInput(Unsure):
    """The file or a service this job needs has a problem, so somebody should look at it."""


def tag(stream, name):
    return stream.get("tags", {}).get(name, "")


def flagged(stream, *names):
    return any(stream.get("disposition", {}).get(name) for name in names)


def ffprobe(video, *options):
    result = subprocess.run(["ffprobe", "-v", "error", *options, "-of", "json", video],
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
    if result.returncode:
        raise BadInput("video unreadable")
    return json.loads(result.stdout)


def read_cues(raw):
    try:
        return [(start / 1000, end / 1000, text) for start, end, text in srt.parse(raw)]
    except ValueError as e:
        raise BadInput(str(e)) from None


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
            failed += f"; {name}: {e or type(e).__name__}"
            continue
        for item in items:
            if video.startswith(item["path"].rstrip("/") + "/"):
                return item["originalLanguage"]["name"].split(" (")[0]
    raise BadInput("original language unknown" + failed)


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
    raise Unsure("no audio track in the original language")


def read_audio(video, index):
    # Raw PCM has no timestamps: fill holes with silence, or every later word is too early. No first_pts: ffmpeg applies
    # it again at every change of the audio format, and every later word would be too late.
    command = ["ffmpeg", "-v", "error", "-i", video, "-map", f"0:{index}",
               "-af", "aresample=async=1", "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"]
    result = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE)
    if result.returncode:
        raise BadInput("audio unreadable")
    return np.frombuffer(result.stdout, np.float32)


def late_start(video, streams, index):
    """Return how many seconds after the video file the audio stream starts; read_audio leaves that silence out."""
    starts = {stream["index"]: float(stream.get("start_time", 0)) for stream in streams
              if stream.get("codec_type") in ("audio", "video")}
    # ffprobe reads only the first 5 MB for start_time. A stream that starts later gets the start of the file, so look
    # at its first packet too. The later one is right: a packet can begin with samples that the decoder drops.
    packets = ffprobe(video, "-select_streams", str(index), "-read_intervals", "%+#1",
                      "-show_entries", "packet=pts_time")["packets"]
    start = max([starts[index], *(float(packet["pts_time"]) for packet in packets if "pts_time" in packet)])
    return start - min(starts.values())


def cues_of(words):
    """Join words, [(start_s, end_s, text)], into cues.

    A cue ends at a pause, at the end of a sentence or after about 70 characters.
    """
    groups = []
    for word in words:
        group = groups[-1] if groups else None
        if (not group or word[0] - group[-1][1] > .7 or len(" ".join(w[2] for w in group)) > 70
                or re.search(r"[.?!。？！]\s*$", group[-1][2])):
            groups.append([word])
        else:
            group.append(word)
    return [(group[0][0], group[-1][1], " ".join(word[2].strip() for word in group)) for group in groups]


def transcribe(video, streams):
    """Return the words of the dialogue in the original language, [(start_s, end_s, text)]."""
    language = original_language(video)
    if language not in LANGUAGES:
        raise Unsure(f"unsupported language: {language}")
    code, tags = LANGUAGES[language]
    index = audio_track(streams, tags)
    pcm = read_audio(video, index)

    import transcribe_cpp as T
    with T.Model(ASR_MODEL, backend="vulkan") as model, model.session() as session:
        try:
            result = session.run(pcm, language=code, timestamps="word")
        except T.OutputTruncated as e:  # may be incomplete: the coverage check below decides
            result = e.partial_result
    seconds = len(pcm) / RATE
    del pcm  # up to 1 GB, and the embedding needs the memory
    if result is None:
        raise BadInput("transcription aborted")
    if not result.words:
        raise Unsure("empty transcript")
    end = result.words[-1].t1_ms / 1000
    if end < MIN_COVERAGE * seconds:
        raise Unsure(f"incomplete transcript: {end / seconds:.0%}")
    late = late_start(video, streams, index)
    return [(word.t0_ms / 1000 + late, word.t1_ms / 1000 + late, word.text) for word in result.words]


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
        raise BadInput(f"video not found: {video}")
    order = sorted(range(len(cues)), key=lambda i: cues[i][0])
    sub = [cues[i] for i in order]

    words = transcribe(video, ffprobe(video, "-show_streams")["streams"])
    fitted, info = timefit.retime(sorted(cues_of(words), key=lambda cue: cue[0]), sub, embed)

    times = [None] * len(cues)
    for i, (start, end) in zip(order, fitted):
        times[i] = (round(start * 1000), round(end * 1000))
    timefit.check([word[:2] for word in words], [cue[:2] for cue in cues],
                  [(start / 1000, end / 1000) for start, end in times])
    return {"times": times, **info}


def main():
    code = 0
    try:
        result = work(json.load(sys.stdin.buffer))
    except Unsure as e:
        result, code = {"why": str(e)}, 2 if isinstance(e, BadInput) else 0  # LEVELS in server.py
    except Exception as e:
        traceback.print_exc()
        result, code = {"why": f"{type(e).__name__}: {e}"}, 1
    print(json.dumps(result))
    sys.exit(code)


if __name__ == "__main__":
    main()
