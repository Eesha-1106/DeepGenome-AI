"""Render the evidence record as one self-contained HTML page."""

from __future__ import annotations

from jinja2 import Environment, PackageLoader, select_autoescape

WIDTH, HEIGHT = 720, 120
STATUS = {"not_available": "Not run", "not_usable": "Could not judge", "failed": "Failed"}
CHECKS = {
    "visual": (
        "Face",
        "Looks at face images taken from across the video for traces of face swapping or "
        "face reenactment.",
    ),
    "voice": (
        "Voice",
        "Measures the tone, brightness and loudness of the sound and compares them with real "
        "and fake recordings.",
    ),
    "sync": (
        "Lip-sync",
        "Compares how far the mouth opens with how loud the sound is, moment by moment.",
    ),
    "abr": (
        "Behaviour (ABR)",
        "Hides parts of the facial movement, predicts them from the rest, and measures how far "
        "the prediction is from what really happened.",
    ),
}


def timestamp(seconds: float) -> str:
    minutes, rest = divmod(round(max(seconds, 0), 1), 60)
    return f"{int(minutes)}:{rest:04.1f}"


def chart(times: list[float], values: list, top: float, total: float) -> str:
    """SVG path for one signal. The line breaks where the signal has a gap."""
    if not times:
        return ""
    steps = sorted(b - a for a, b in zip(times, times[1:]))
    gap = max(3 * steps[len(steps) // 2], 0.2) if steps else 1.0
    path, previous = [], None
    for t, v in zip(times, values):
        if v is None:
            previous = None
            continue
        command = "M" if previous is None or t - previous > gap else "L"
        path.append(f"{command}{t / total * WIDTH:.1f},{HEIGHT * (1 - v / top):.1f}")
        previous = t
    return "".join(path)


def _spans(spans: list, limit: int = 8) -> str:
    text = ", ".join(f"{timestamp(a)}\u2013{timestamp(b)}" for a, b in spans[:limit])
    return text + (f" and {len(spans) - limit} more" if len(spans) > limit else "")


def _strength(p: float) -> str:
    if p >= 0.75:
        return "This is strong enough to count as likely manipulated."
    if p <= 0.25:
        return "This is low. It does not prove that nothing was changed."
    return "This is in the unclear middle range, so it does not point either way."


def describe(key: str, m: dict) -> tuple[str, list[str]]:
    """A one-line result and a plain explanation for one check."""
    if m["status"] != "completed":
        return STATUS[m["status"]], [m["reason"]]
    if key == "visual":
        p = m["fake_probability"]
        text = [f"{m['faces_checked']} face images were checked.", _strength(p)]
        if m["suspicious"]:
            text.append(f"The face looked most suspicious at {_spans(m['suspicious'])}.")
        return f"{100 * p:.0f}% estimated chance of a fake face", text
    if key == "voice":
        p = m["fake_probability"]
        text = [f"{m['windows_checked']} four-second stretches of sound were checked.", _strength(p)]
        if m["suspicious"]:
            text.append(f"The sound scored highest at {_spans(m['suspicious'])}.")
        if m["older_library_warning"]:
            text.append(
                "The voice model was saved with a different scikit-learn version, so this score "
                "may be unreliable."
            )
        return f"{100 * p:.0f}% estimated chance of a fake voice", text
    if key == "sync":
        rank, shift = m["better_than_chance_percentile"], m["shift_seconds"]
        text = [
            f"The mouth and sound matched better than {rank:.0f}% of trials in which the sound was "
            "deliberately moved out of place."
        ]
        if m["finding"] == "in step":
            return "Lips follow the sound", [
                *text,
                "Good lip-sync does not prove the video is real, because lip-sync fakes are made "
                "to match.",
            ]
        if m["finding"] == "shifted":
            side = "after" if shift > 0 else "before"
            return f"Sound comes {abs(shift):.1f} seconds {side} the lips", [
                *text,
                "The two match, but not at the same time. Editing or a recording delay can cause this.",
            ]
        return "No clear match between lips and sound", [
            *text,
            "This can point to a replaced voice, but a narrator, music or noise can also cause it.",
        ]
    text = ["This is supporting evidence only. It does not affect the overall result."]
    if m["suspicious"]:
        text.insert(0, f"Movement was most unusual at {_spans(m['suspicious'])}.")
    rank = m["unusualness_percentile"]
    return f"More unusual than {rank:.0f}% of real reference videos", text


def render(evidence: dict, faces: list[dict]) -> str:
    env = Environment(
        loader=PackageLoader("deepgenome"), autoescape=select_autoescape(default=True)
    )
    env.filters["clock"] = timestamp
    modules = evidence["modules"]
    total = evidence["file"]["analysed_seconds"] or 1.0
    checks = []
    for key, (name, about) in CHECKS.items():
        headline, details = describe(key, modules[key])
        checks.append({"name": name, "about": about, "headline": headline, "details": details})
    charts = []
    for key, title, field, top, line, label in (
        ("visual", "Face: chance it is fake", "frame_probability", 1.0, 0.75, "75%"),
        ("voice", "Voice: chance it is fake", "window_probability", 1.0, 0.75, "75%"),
        ("abr", "ABR: how unusual the movement is", "frame_percentile", 100.0, 99.0,
         "99th percentile"),
    ):  # fmt: skip
        m = modules[key]
        if m["status"] == "completed":
            bands = [(a / total * WIDTH, max((b - a) / total * WIDTH, 2)) for a, b in m["suspicious"]]
            charts.append(
                {
                    "title": title,
                    "path": chart(m["times"], m[field], top, total),
                    "line": HEIGHT * (1 - line / top),
                    "bands": bands,
                    "note": f"Above the {label} line (dashed) at {_spans(m['suspicious'])}."
                    if m["suspicious"]
                    else f"No stretch goes above the {label} line (dashed).",
                }
            )
    lips = None
    if modules["sync"]["status"] == "completed":
        m = modules["sync"]
        mouth_top = max((v for v in m["mouth"] if v is not None), default=1.0) or 1.0
        lips = {
            "mouth": chart(m["times"], m["mouth"], mouth_top, total),
            "sound": chart(m["times"], m["loudness"], max(m["loudness"]) or 1.0, total),
        }
    return env.get_template("report.html.j2").render(
        e=evidence, faces=faces, checks=checks, charts=charts, lips=lips, total=total,
        width=WIDTH, height=HEIGHT,
    )  # fmt: skip
