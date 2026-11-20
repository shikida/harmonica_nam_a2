import argparse
import math
import random
import sys
import wave
from array import array
from pathlib import Path


SAMPLE_RATE = 48_000
DURATION_SECONDS = 600
CYCLES = 24
NOTES_PER_CYCLE = 32
NOTE_SAMPLES = 30_720
SWEEP_SAMPLES = 192_000
SILENCE_SAMPLES = 24_960
TABLE_SIZE = 2_048
MAX_AMPLITUDE = 0.62


def build_wavetable() -> list[float]:
    harmonics = (1.0, 0.45, 0.28, 0.16, 0.10, 0.07, 0.05)
    table = [
        sum(
            weight * math.sin(2.0 * math.pi * harmonic * i / TABLE_SIZE)
            for harmonic, weight in enumerate(harmonics, start=1)
        )
        for i in range(TABLE_SIZE)
    ]
    peak = max(abs(value) for value in table)
    return [value / peak for value in table]


def midi_frequency(note: int) -> float:
    return 440.0 * 2.0 ** ((note - 69) / 12.0)


def interpolate(table: list[float], phase: float) -> float:
    position = phase * TABLE_SIZE
    index = int(position)
    fraction = position - index
    return table[index] * (1.0 - fraction) + table[(index + 1) % TABLE_SIZE] * fraction


def pcm_bytes(samples: array) -> bytes:
    if sys.byteorder != "little":
        samples.byteswap()
    return samples.tobytes()


def write_silence(output: wave.Wave_write, count: int) -> None:
    output.writeframesraw(bytes(count * 2))


def write_notes(
    output: wave.Wave_write,
    table: list[float],
    rng: random.Random,
    cycle: int,
) -> None:
    note_choices = list(range(60, 87))
    rng.shuffle(note_choices)
    levels = (0.12, 0.22, 0.38, 0.55)

    for index in range(NOTES_PER_CYCLE):
        note = note_choices[index % len(note_choices)]
        frequency = midi_frequency(note)
        phase = rng.random()
        second_note = index % 4 == 3
        second_phase = rng.random()
        second_frequency = midi_frequency(note + rng.choice((3, 4, 5, 7)))
        level = levels[(index + cycle) % len(levels)]
        samples = array("h")
        attack = int(SAMPLE_RATE * 0.012)
        release = int(SAMPLE_RATE * 0.035)
        release_start = NOTE_SAMPLES - release

        for sample_index in range(NOTE_SAMPLES):
            envelope = min(
                1.0,
                sample_index / attack,
                (NOTE_SAMPLES - sample_index) / release,
            )
            value = interpolate(table, phase)
            phase = (phase + frequency / SAMPLE_RATE) % 1.0
            if second_note:
                value = (
                    0.72 * value
                    + 0.28 * interpolate(table, second_phase)
                )
                second_phase = (
                    second_phase + second_frequency / SAMPLE_RATE
                ) % 1.0
            sample = max(-0.95, min(0.95, value * level * envelope))
            samples.append(round(sample * 32767))

        output.writeframesraw(pcm_bytes(samples))


def write_sweep(output: wave.Wave_write) -> None:
    half = SWEEP_SAMPLES // 2
    phase = 0.0
    samples = array("h")

    for index in range(SWEEP_SAMPLES):
        position = index if index < half else SWEEP_SAMPLES - 1 - index
        progress = position / (half - 1)
        frequency = 80.0 * (12_000.0 / 80.0) ** progress
        envelope = min(1.0, index / 2_400, (SWEEP_SAMPLES - 1 - index) / 2_400)
        samples.append(round(0.18 * envelope * math.sin(2.0 * math.pi * phase) * 32767))
        phase = (phase + frequency / SAMPLE_RATE) % 1.0

    output.writeframesraw(pcm_bytes(samples))


def generate(output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    table = build_wavetable()
    rng = random.Random(20261120)

    with wave.open(str(output_path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(SAMPLE_RATE)

        for cycle in range(CYCLES):
            write_notes(output, table, rng, cycle)
            write_sweep(output)
            write_silence(output, SILENCE_SAMPLES)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a 10-minute, varied dry excitation signal for NAM training."
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path(__file__).with_name("harmonica_training_input.wav"),
        help="Output WAV file path",
    )
    args = parser.parse_args()
    generate(args.output)
    print(
        f"Generated {args.output} "
        f"({DURATION_SECONDS} s, {SAMPLE_RATE} Hz, mono, 16-bit PCM)"
    )


if __name__ == "__main__":
    main()
