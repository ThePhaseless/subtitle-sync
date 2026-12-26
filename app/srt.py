"""Read cues from an .srt file and replace their time stamps, without touching any other byte."""
import re

CUE = re.compile(
    rb"(\d+):(\d\d):(\d\d)([,.])(\d{1,3})([ \t]*-->[ \t]*)(\d+):(\d\d):(\d\d)([,.])(\d{1,3})(?!\d)")


def _ms(hours, minutes, seconds, ms):
    return ((int(hours) * 60 + int(minutes)) * 60 + int(seconds)) * 1000 + int(ms)


def _stamp(ms, separator):
    seconds, ms = divmod(max(0, ms), 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return b"%02d:%02d:%02d%s%03d" % (hours, minutes, seconds, separator, ms)


def parse(raw):
    """Return [(start_ms, end_ms, text)] in file order. The text is only for matching."""
    cues = list(CUE.finditer(raw))
    # An unread cue would stay at its old time while the others move, and splice could not see it.
    unread = raw.count(b"-->") - len(cues)
    if unread:
        raise ValueError(f"{unread} timing line{'s' if unread > 1 else ''} cannot be read")
    try:
        raw.decode()
        encoding = "utf-8"
    except UnicodeDecodeError:
        encoding = "cp1250"
    out = []
    for i, cue in enumerate(cues):
        last = i + 1 == len(cues)
        block = raw[cue.end():None if last else cues[i + 1].start()]
        lines = block.rstrip().splitlines()[1:]  # the first item is the rest of the timing line
        if not last and lines and lines[-1].strip().isdigit():
            lines.pop()  # the index of the next cue
        text = b"\n".join(lines).decode(encoding, errors="replace").strip()
        out.append((_ms(*cue.group(1, 2, 3, 5)), _ms(*cue.group(7, 8, 9, 11)), text))
    return out


def splice(raw, times):
    """Return raw with the stamps of its cues replaced by times, [(start_ms, end_ms)] in file order."""
    count = len(CUE.findall(raw))
    if len(times) != count:
        raise ValueError(f"{len(times)} times for {count} cues")
    new = iter(times)

    def replace(cue):
        start, end = next(new)
        return _stamp(start, cue[4]) + cue[6] + _stamp(end, cue[10])

    out = CUE.sub(replace, raw)
    if CUE.sub(b"", out) != CUE.sub(b"", raw):
        raise ValueError("the text would change")
    return out
