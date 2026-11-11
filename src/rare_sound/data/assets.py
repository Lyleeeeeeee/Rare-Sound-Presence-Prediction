"""Check downloaded official audio ZIPs; downloading is deliberately explicit."""

import argparse
import hashlib
import json
from ..runtime import PATHS


def verify_file(path, expected_size, checksum):
    if path.stat().st_size != expected_size:
        raise ValueError(f"Archive size mismatch: {path.name}")
    algorithm, expected = checksum.split(":", 1)
    hasher = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            hasher.update(block)
    if hasher.hexdigest() != expected:
        raise ValueError(f"Archive checksum mismatch: {path.name}")
    return {"bytes": expected_size, "checksum": checksum}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--list",
        action="store_true",
        help="Print source URLs; do not read or write archives",
    )
    args = parser.parse_args()
    entries = json.loads((PATHS.data_dir / "download_manifest.json").read_text())
    entries = [entry for entry in entries if ".mixture_data." in entry["key"]]
    if args.list:
        print(
            json.dumps(
                [
                    {k: entry[k] for k in ["key", "size", "checksum", "url"]}
                    for entry in entries
                ],
                indent=2,
            )
        )
        return
    # Verify everything first, so missing/corrupt archives cannot create partial success markers.
    verified = [
        (
            entry,
            verify_file(
                PATHS.archive_dir / entry["key"], entry["size"], entry["checksum"]
            ),
        )
        for entry in entries
    ]
    for entry, record in verified:
        record["url"] = entry["url"]
        marker = PATHS.archive_dir / (entry["key"] + ".verified.json")
        marker.write_text(json.dumps(record, indent=2) + "\n")
    print(f"Verified {len(verified)} official mixture archives")
