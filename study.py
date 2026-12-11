"""Compare fan anomaly scores under MIMII DUE recording conditions."""

import argparse
import json
import re
import zipfile
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import welch
from scipy.stats import rankdata

CLIP = re.compile(
    r"section_(\d+)_(source|target)_(train|test)_(normal|anomaly)_"
)


def clip_features(audio, rate):
    if audio.ndim == 2:
        audio = audio[:, 0]
    original_type = audio.dtype
    audio = audio.astype(np.float64)
    if np.issubdtype(original_type, np.integer):
        bounds = np.iinfo(original_type)
        if bounds.min == 0:
            audio -= (bounds.max + 1) / 2
        audio /= max(abs(bounds.min), bounds.max)

    level = float(20 * np.log10(max(np.sqrt(np.mean(audio**2)), 1e-10)))
    frequencies, power = welch(audio, fs=rate, nperseg=min(2048, len(audio)))
    edges = np.geomspace(40, min(7800, rate / 2), 25)
    bands = np.array([
        power[(frequencies >= low) & (frequencies < high)].sum()
        for low, high in zip(edges[:-1], edges[1:])
    ])
    # Relative spectral shape reduces sensitivity to overall recording level.
    spectrum = 10 * np.log10(np.maximum(bands / max(bands.sum(), 1e-20), 1e-10))
    return np.r_[level, spectrum]


def load_archive(path):
    groups = defaultdict(list)
    with zipfile.ZipFile(path) as archive:
        for member in sorted(archive.namelist()):
            filename = Path(member).name
            match = CLIP.match(filename)
            if not match or not filename.endswith(".wav"):
                continue
            rate, audio = wavfile.read(BytesIO(archive.read(member)))
            groups[match.groups()].append(clip_features(audio, rate))
    if not groups:
        raise ValueError("No matching MIMII DUE fan WAV files found in the ZIP.")
    return {key: np.vstack(value) for key, value in groups.items()}


def auc(normal, abnormal):
    ranks = rankdata(np.r_[normal, abnormal])
    n, m = len(normal), len(abnormal)
    return float((ranks[n:].sum() - m * (m + 1) / 2) / (n * m))


def run(groups, seed):
    sections = sorted({key[0] for key in groups if key[2] == "test"})
    random = np.random.default_rng(seed)
    results = []
    for section in sections:
        source = groups[section, "source", "train", "normal"]
        if len(source) < 10:
            raise ValueError(f"Section {section} has too few normal training clips.")
        training, calibration = np.split(
            source[random.permutation(len(source))], [int(0.8 * len(source))]
        )
        for model, features, floor, align in (
            ("Sound level", slice(0, 1), 0.1, False),
            ("Spectral profile", slice(1, None), 1.0, False),
            ("Adjusted level", slice(0, 1), 0.1, True),
        ):
            reference = training[:, features]
            location = np.median(reference, axis=0)
            mad = np.median(np.abs(reference - location), axis=0)
            scale = np.maximum(1.4826 * mad, floor)

            def score(clips):
                distance = (clips[:, features] - location) / scale
                return np.sqrt(np.mean(distance**2, axis=1))

            threshold = float(np.quantile(score(calibration), 0.95))
            for domain in ("source", "target"):
                if align and domain == "source":
                    continue
                offset = 0
                if align:
                    target_reference = groups[section, "target", "train", "normal"]
                    offset = float(np.median(target_reference[:, 0]) - location[0])

                def test_scores(label):
                    clips = groups[section, domain, "test", label]
                    if align:
                        clips = clips.copy()
                        clips[:, 0] -= offset
                    return score(clips)

                normal = test_scores("normal")
                abnormal = test_scores("anomaly")
                results.append({
                    "section": section,
                    "model": model,
                    "domain": domain,
                    "normal_clips": len(normal),
                    "anomalous_clips": len(abnormal),
                    "threshold": threshold,
                    "level_offset_db": offset,
                    "false_alarm_rate": float(np.mean(normal > threshold)),
                    "detection_rate": float(np.mean(abnormal > threshold)),
                    "roc_auc": auc(normal, abnormal),
                })
    if not results:
        raise ValueError("The archive contains no matching test sections.")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="MIMII DUE dev_data_fan.zip")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, help="Write full results as JSON")
    args = parser.parse_args()
    try:
        results = run(load_archive(args.archive), args.seed)
    except (OSError, KeyError, ValueError, zipfile.BadZipFile) as error:
        parser.exit(1, f"Could not run study: {error}\n")
    if args.output:
        args.output.write_text(
            json.dumps({"seed": args.seed, "results": results}, indent=2) + "\n",
            encoding="utf-8",
        )
    print(f"{'Section':<9}{'Model':<20}{'Condition':<12}{'False alarms':>13}"
          f"{'Detected':>12}{'ROC AUC':>10}")
    for row in results:
        print(f"{row['section']:<9}{row['model']:<20}{row['domain']:<12}"
              f"{row['false_alarm_rate']:>13.1%}{row['detection_rate']:>12.1%}"
              f"{row['roc_auc']:>10.3f}")


if __name__ == "__main__":
    main()
