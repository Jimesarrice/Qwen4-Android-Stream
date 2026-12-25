"""Prepare exact-length, deterministic prompts for long-context device runs."""
import argparse
from pathlib import Path
from random import Random

from tokenizers import Tokenizer

from run import DEFAULT_TOKENIZER
from qwen4_codec import load_qwen4_codec


def prompt_ids(tokenizer, lengths):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    prefix = encode(
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        "<|im_start|>user\nBelow is a simulated incident ledger for a warehouse network.\n"
        "The ledger starts with incident Orion-17, which affected the refrigeration system.\n"
    )
    suffix = encode(
        "\n--- End of ledger ---\n"
        "Write a detailed handover memo. Identify the system affected by incident Orion-17, "
        "then give ten numbered verification steps and explain the purpose of each step."
        "<|im_end|>\n<|im_start|>assistant\n<think></think>"
    )
    words = (
        ("north loading dock", "central cold store", "west inventory office", "south generator room"),
        ("reported a temperature spike", "lost a telemetry heartbeat", "dropped an inventory update",
         "rejected a controller checksum", "detected a voltage fluctuation"),
        ("checked the backup controller", "restarted the message broker", "calibrated the backup sensor",
         "compared the previous shift log", "isolated the secondary feed", "confirmed the alert threshold"),
    )
    rng = Random(642128)
    records = prefix.copy()
    row = 0
    while len(records) + len(suffix) < max(lengths):
        row += 1
        site, incident, response = (rng.choice(options) for options in words)
        records.extend(encode(
            f"\nRecord {row:05d} at {rng.randrange(24):02d}:{rng.randrange(60):02d}. "
            f"The {site} {incident}. The technician {response}; "
            f"reference value {rng.randint(120, 990)}, duration {rng.randint(1, 55)} minutes."
        ))
    for length in lengths:
        if length < len(prefix) + len(suffix):
            raise ValueError("requested context is too short for the benchmark template")
        yield length, records[:length - len(suffix)] + suffix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("lengths", nargs="*", type=int, default=[65536, 131072])
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    args = parser.parse_args()
    tokenizer = load_qwen4_codec(args.tokenizer) or Tokenizer.from_file(str(args.tokenizer))
    args.output.mkdir(parents=True, exist_ok=True)
    for length, ids in prompt_ids(tokenizer, args.lengths):
        (args.output / f"prompt-{length}.ids").write_text(" ".join(map(str, ids)), encoding="ascii")


if __name__ == "__main__":
    main()
