"""Enable protected associative memory and observe one causal state transition."""
from dataclasses import replace

import numpy as np
from vectra import VectraConfig, VectraModel
from vectra.config import MemoryConfig


def main():
    memory = MemoryConfig(enabled=True, key_size=4, value_size=4, protection=True)
    model = VectraModel.initialize(replace(VectraConfig.profile("debug"), memory=memory))
    initial = model.initial_state()
    _, state, _ = model.forward_step([65], initial)
    assert state.memory.shape == (1, 4, 4)
    assert not np.any(initial.memory) and np.any(state.memory)
    assert np.any(state.protection)
    print(f"Associative state {state.memory.shape}, protection bank {state.protection.shape}")


if __name__ == "__main__":
    main()
