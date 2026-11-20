import argparse
import json
import math
from pathlib import Path
from typing import Any


SAMPLE_RATE = 48_000
TAPS = [6] * 14 + [15, 15] + [6] * 7
DILATIONS = [1, 3, 7, 17, 41, 101, 239, 1, 3, 7, 17, 41, 101, 239, 1, 13, 1, 3, 7, 17, 41, 101, 239]
CHANNELS = 3
HEAD_TAPS = 16
WEIGHT_COUNT = CHANNELS + sum(9 * tap + 18 for tap in TAPS) + CHANNELS * HEAD_TAPS + 2
ACTIVATION = {"type": "LeakyReLU", "negative_slope": 0.01}


def build_weights() -> list[float]:
    weights = [1.0] * CHANNELS

    for index, tap_count in enumerate(TAPS):
        weights.extend([0.0] * (9 * tap_count))
        bias = [0.0] * CHANNELS
        input_mixer = [0.0] * CHANNELS
        layer_1x1 = [0.0] * (CHANNELS * CHANNELS)
        layer_1x1_bias = [0.0] * CHANNELS

        if index == len(TAPS) - 1:
            input_mixer = [1.5, -1.5, 1.5]
            bias = [0.0, 0.0, -0.75]

        weights.extend(bias)
        weights.extend(input_mixer)
        weights.extend(layer_1x1)
        weights.extend(layer_1x1_bias)

    head = [0.0] * (CHANNELS * HEAD_TAPS)
    current_sample = HEAD_TAPS - 1
    head[current_sample] = 0.5
    head[HEAD_TAPS + current_sample] = -0.5
    head[2 * HEAD_TAPS + current_sample] = -0.1
    weights.extend(head)
    weights.extend([-0.00075, 1.0])

    if len(weights) != WEIGHT_COUNT:
        raise ValueError(f"Expected {WEIGHT_COUNT} weights, got {len(weights)}")
    if not all(math.isfinite(value) for value in weights):
        raise ValueError("Model weights must all be finite.")
    return weights


def build_model() -> dict[str, Any]:
    lite_model = {
        "version": "0.7.0",
        "architecture": "WaveNet",
        "sample_rate": SAMPLE_RATE,
        "config": {
            "layers": [
                {
                    "channels": CHANNELS,
                    "bottleneck": CHANNELS,
                    "kernel_sizes": TAPS,
                    "dilations": DILATIONS,
                    "activation": [ACTIVATION.copy() for _ in TAPS],
                    "gating_mode": ["none"] * len(TAPS),
                    "head1x1": {"active": False},
                    "head": {"kernel_size": HEAD_TAPS},
                }
            ],
            "head": None,
            "head_scale": 1.0,
        },
        "weights": build_weights(),
    }

    model = {
        "version": "0.7.0",
        "architecture": "SlimmableContainer",
        "sample_rate": SAMPLE_RATE,
        "metadata": {
            "name": "Synthetic Harmonica Overdrive A2 Lite",
            "gear_make": "Synthetic",
            "gear_model": "Harmonica Overdrive Test Circuit",
            "gear_type": "amp",
            "tone_type": "synthetic overdrive",
            "modeled_by": "Synthetic test model; not a real capture",
        },
        "config": {
            "submodels": [
                {
                    "max_value": 1.0,
                    "model": lite_model,
                }
            ]
        },
    }
    validate_model(model)
    return model


def validate_model(model: dict[str, Any]) -> None:
    submodels = model["config"]["submodels"]
    if len(submodels) != 1:
        raise ValueError("The test model must contain exactly one Lite submodel.")

    lite = submodels[0]["model"]
    layer = lite["config"]["layers"][0]
    if (
        model["architecture"] != "SlimmableContainer"
        or model["sample_rate"] != SAMPLE_RATE
        or lite["architecture"] != "WaveNet"
        or lite["sample_rate"] != SAMPLE_RATE
        or layer["channels"] != CHANNELS
        or layer["bottleneck"] != CHANNELS
        or layer["kernel_sizes"] != TAPS
        or layer["dilations"] != DILATIONS
        or layer["head"]["kernel_size"] != HEAD_TAPS
        or len(lite["weights"]) != WEIGHT_COUNT
    ):
        raise ValueError("The generated file does not match the Pocket AMP A2 Lite shape.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a synthetic Pocket AMP A2 NAM test model.")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path(__file__).with_name("harmonica_synthetic_a2.nam"),
        help="Output .nam file path",
    )
    args = parser.parse_args()

    model = build_model()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {args.output} ({WEIGHT_COUNT} weights, {SAMPLE_RATE} Hz)")


if __name__ == "__main__":
    main()
