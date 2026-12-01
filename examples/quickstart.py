"""Train the debug model for two byte predictions with a checkpoint round trip."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from vectra import ByteTokenizer, VectraConfig, VectraModel


def main():
    config = replace(VectraConfig.profile("debug"), allow_updates=True)
    model = VectraModel.initialize(config)
    first, second, third = ByteTokenizer().encode("abc")
    state = model.initial_state()
    logits, _ = model.forward_sequence([[first, second]], state, return_all_logits=True)
    assert logits.shape == (1, 2, 260)

    _, state, update = model.propose_streaming_step([first], state, [second])
    model.apply_update(update)
    with TemporaryDirectory() as folder:
        path = Path(folder) / "example.vectra"
        model.save_checkpoint(path, include_state=True, state=state)
        restored, restored_state = VectraModel.load_checkpoint(path, return_state=True)
        np.testing.assert_array_equal(restored_state.hidden, state.hidden)

    logits, _, update = restored.propose_streaming_step([second], restored_state, [third])
    restored.apply_update(update)
    assert restored.version == 2 and np.isfinite(logits).all()
    print(f"Logits shape {logits.shape}, model version {restored.version}")


if __name__ == "__main__":
    main()
