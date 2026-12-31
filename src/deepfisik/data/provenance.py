"""File fingerprints and optional preprocessing metadata for prepared datasets."""
import hashlib
import json
from pathlib import Path


def checkpoint_digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def graph_metadata(root):
    """Support local summaries and the shared summary of an older graph export."""
    root = Path(root)
    for folder in (root, root.parent):
        path = folder / "graph_summary" / "preprocessing.json"
        if path.is_file():
            return json.loads(path.read_text())
    return None


def input_fingerprints(roots):
    """Recognize repeated prepared CSVs even when the graph folders are copied."""
    digests = set()
    for root in roots:
        path = Path(root) / "dataset.json"
        if path.is_file():
            digest = json.loads(path.read_text()).get("input_sha256")
            if digest:
                if digest in digests:
                    raise ValueError("The same input CSV appears in more than one class")
                digests.add(digest)
    return digests


def check_independent(roots, metadata):
    if input_fingerprints(roots).intersection(metadata.get("training_inputs", [])):
        raise ValueError("This input CSV was used during training. Use independent movies.")
