"""Read the historical interaction head names from repository checkpoints."""
from deepfisik.data.interaction_labels import INTERACTION_FIELDS


def canonical_interaction_state(state, model_name):
    if any(key.startswith("module.") for key in state):
        unwrapped = {}
        for key, value in state.items():
            name = key[7:] if key.startswith("module.") else key
            if name in unwrapped:
                raise ValueError(f"Duplicate checkpoint parameter after removing module prefix: {name}")
            unwrapped[name] = value
        state = unwrapped
    if model_name not in ("dimer", "trimer", "tetramer"):
        return state

    names = INTERACTION_FIELDS[model_name]
    current = [name + "Out" for name in names]
    # The original dimer heads were unnumbered. Trimer/tetramer heads began at 1.
    if model_name == "dimer":
        old = ["APOut", "DROut"]
    else:
        old = [name[:2] + str(int(name[2:]) - 1) + "Out" for name in names]
    available = {key.partition(".")[0] for key in state}
    # Shift the complete old schema as a unit. Old and new numbering overlap
    # for trimers/tetramers, so remapping individual matches would swap heads.
    if available.intersection(set(current) | set(old)) != set(old):
        return state
    rename = dict(zip(old, current))
    result = {}
    for key, value in state.items():
        head, dot, rest = key.partition(".")
        result[rename.get(head, head) + dot + rest] = value
    return result
