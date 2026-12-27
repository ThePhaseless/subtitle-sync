# subtitle-sync

Retimes the subtitles [Bazarr](https://www.bazarr.media) downloads to the speech in the video, by matching what the lines mean. The subtitle can be in a different language than the speech.

## How it works

subtitle-sync speaks LAPSE's HTTP API, so choose LAPSE as the sync engine in Bazarr and give it this service's address.

1. It transcribes the audio in the original language, which it asks Sonarr or Radarr for (one of them is enough). The transcript is only a timing reference: it never appears in a response, a log or a file.
2. It pairs the subtitle's lines with the transcript by meaning, works out the shift, the speed and the cuts, and changes only the time stamps. The service checks that everything else in the file is byte for byte the same before it answers.
3. It compares the old and the new times with the spoken words. The original comes back unless the measured agreement with the spoken words rises by at least .03 over the whole file and falls by no more than .08 in any checked 5-minute section (one starts every 2.5 minutes).
4. When it leaves a file alone, the answer is `unsure` with the reason. That is also the answer for a subtitle that is already in sync.

## Running it

The image is `ghcr.io/thephaseless/subtitle-sync:main`, for `linux/amd64`. It listens on port 8080 and runs as uid 1000. The root file system can be read-only as long as `/tmp` is writable.

Mount the media at the same path that Bazarr, Sonarr and Radarr use. Read-only is enough.

| Variable | Default | Meaning |
| --- | --- | --- |
| `MODELS` | | Directory with the downloaded models |
| `SONARR_URL` | `http://sonarr:8989` | Used to look up the original language of a series |
| `SONARR_API_KEY` | | |
| `RADARR_URL` | `http://radarr:7878` | Used to look up the original language of a film |
| `RADARR_API_KEY` | | |
| `LOG_FORMAT` | `text` | `text` for coloured lines, `json` for one JSON object per line |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING` or `ERROR` |

Transcription needs a GPU with Vulkan (pass `/dev/dri` to the container). Everything else runs on the CPU. Loading the LaBSE model takes about 3.3 GB of memory for a moment, then about 2.1 GB until the job ends.

### Models

Download the models once, before the first start. They take 4.2 GB, and the directory must be writable by uid 1000 for this step:

```bash
docker run --rm -v /path/to/models:/models -e MODELS=/models ghcr.io/thephaseless/subtitle-sync:main /app/fetch-models.sh
```

A second run skips the files that are already there. Run the script again after an update of the image, because a new version may need a newer model.

| Model | Used for | Licence |
| --- | --- | --- |
| [LaBSE](https://huggingface.co/sentence-transformers/LaBSE) | Comparing lines across languages | Apache-2.0 |
| [Cohere Transcribe 2.0](https://huggingface.co/handy-computer/cohere-transcribe-2.0-gguf) (GGUF, Q8_0) | Transcription | Apache-2.0 |

## Log

One line per request, without any subtitle text. By default the lines are coloured text for people:

```text
22:16:12 INFO    synced    file="film.pl.srt" offset_ms=-1951 parts=1 duration_s=179
22:18:03 INFO    skipped   file="film.en.srt" reason="no improvement: 0.612 -> 0.608" duration_s=92
22:18:04 WARNING skipped   file="film.de.srt" reason="video not found" duration_s=0
```

With `LOG_FORMAT=json`, each of them is a JSON object with the same fields:

```json
{"time": "2026-01-01T22:16:12.480Z", "level": "INFO", "msg": "synced", "file": "film.pl.srt", "offset_ms": -1951, "parts": 1, "duration_s": 179}
```

| Level | Meaning |
| --- | --- |
| `INFO` | `synced`: the subtitle got new times. `skipped`: it stays as it was. |
| `WARNING` | `skipped`: a problem with the video, the subtitle, Sonarr or Radarr. `cancelled`: the client left. |
| `ERROR` | `failed`: a fault of the service. |
| `DEBUG` | What the worker printed, for every request. |

For `WARNING` and `ERROR`, a `worker output` line with everything the worker printed comes first, if there is any. It appears only when the worker has ended.

`offset_ms` is the median shift, and `parts` is the number of pieces with their own shift.

## Limits

- Only `.srt` files are retimed. Other formats, and requests that name a reference file or a subtitle track, get `unsure`. A chosen audio track is ignored: the service always uses the original language.
- A file that needs more than 7 jumps stays unresolved. So does one with a timing line that cannot be read.
- In accepted files with 6 or 7 jumps, up to about 3% of the lines, those around the cuts, can still be off.
- In a file of up to about 80 lines with two or more cuts, a section with only a few matching lines can get its neighbour's shift. The service refuses the file when fewer than half of the matching lines agree with the result, but a smaller error can get through.
- The check of the new times cannot see everything:
  - A stretch that was in sync and becomes wrong is usually caught when it is 5 minutes long (placed 4 s wrong: 21 of 22 test files, 1 s wrong: 18 of 22), and less often when it is shorter (1 minute, 4 s wrong: 13 of 22).
  - A stretch that was already out of sync can stay wrong or get worse while the rest of the file is repaired, because its agreement cannot fall much further.
  - An error in the transcript's own word times is invisible.
- Transcription covers English, French, German, Italian, Spanish, Portuguese, Greek, Dutch, Polish, Chinese, Japanese, Korean, Vietnamese and Arabic. A video with several audio tracks needs language tags on them.
- Every request needs a transcription. A 4K film took about 25 minutes, and a job is stopped after 50.
- One file is retimed at a time. Other requests wait, and Bazarr counts the wait: it gives up 60 minutes after it sent a request, and that file stays as it was. Keep **Concurrent Syncs** at 1 (the default) in Bazarr's subtitle settings. With three 4K films at once, the third would not finish.

## Tests

```bash
PYTHONPATH=app PYTHONDONTWRITEBYTECODE=1 uv run --no-project --python 3.14 --with numpy==2.5.5 python -m unittest discover -s tests -v
```

The tests need neither the models nor a GPU.
