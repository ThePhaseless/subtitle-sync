# subtitle-sync

Sits between [Bazarr](https://www.bazarr.media) and LAPSE, and retimes the subtitles LAPSE is unsure about by matching what the lines mean. The reference can be in a different language than the subtitle.

## How it works

subtitle-sync speaks LAPSE's API, so Bazarr uses it in place of the LAPSE address.

1. It forwards each request to LAPSE. When LAPSE answers `solid`, that answer goes back to Bazarr unchanged.
2. Otherwise it looks for a full text subtitle track inside the video and takes its times as correct.
3. If the video has no such track, it transcribes the audio in the original language, which it asks Sonarr or Radarr for (one of them is enough). The transcript is only a timing reference: it never appears in a response, a log or a file.
4. It pairs the subtitle's lines with the reference lines by meaning, works out the shift, the speed and the cuts, and changes only the time stamps. The service checks that everything else in the file is byte for byte the same before it answers.

When the match is not good enough, the answer is `unsure` with the reason, and Bazarr leaves the file alone.

## Running it

The image is `ghcr.io/thephaseless/subtitle-sync:main`, for `linux/amd64`. It listens on port 8080 and runs as uid 1000. The root file system can be read-only as long as `/tmp` is writable.

Mount the media at the same path that Bazarr, LAPSE, Sonarr and Radarr use. Read-only is enough.

| Variable | Default | Meaning |
| --- | --- | --- |
| `LAPSE_URL` | | Base URL of LAPSE |
| `MODELS` | | Directory with the downloaded models |
| `SONARR_URL` | `http://sonarr:8989` | Used to look up the original language of a series |
| `SONARR_API_KEY` | | |
| `RADARR_URL` | `http://radarr:7878` | Used to look up the original language of a film |
| `RADARR_API_KEY` | | |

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

One line per request, without any subtitle text:

```text
LAPSE_SOLID file="..." video="..."
RETIMED file="..." video="..." reference="embedded track 2 (eng)" pairs=480 share=0.53 parts=2 seconds=94
UNRESOLVED file="..." video="..." lapse="unsure: ..." why="only 12 matching lines" seconds=61
```

`pairs` is the number of matched lines, `share` is the part of the subtitle's lines that agree with the result, and `parts` is the number of pieces with their own shift.

## Limits

- Only `.srt` files are retimed. For other formats you get LAPSE's own answer, and the same goes for requests that name a reference file or a track.
- A file that needs more than 7 jumps stays unresolved. So does one with a timing line that cannot be read.
- In accepted files with 6 or 7 jumps, up to about 3% of the lines, those around the cuts, can still be off.
- In a file of up to about 80 lines with two or more cuts, a section with only a few matching lines can get its neighbour's shift. The service refuses the file when fewer than half of the matching lines agree with the result, but a smaller error can get through.
- An embedded track counts as correct. If its own times are wrong, the subtitle gets the same error.
- Transcription covers English, French, German, Italian, Spanish, Portuguese, Greek, Dutch, Polish, Chinese, Japanese, Korean, Vietnamese and Arabic. A video with several audio tracks needs language tags on them.
- One file is retimed at a time. Other requests wait.

## Tests

```bash
PYTHONPATH=app PYTHONDONTWRITEBYTECODE=1 uv run --no-project --python 3.14 --with numpy==2.5.5 python -m unittest discover -s tests -v
```

The tests need neither the models nor a GPU.
