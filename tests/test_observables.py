import numpy as np

from qrc_cpu_rydberg.readout import PauliObservableBank


def test_all_pauli_observables_on_ground_state() -> None:
    bank = PauliObservableBank.all(3, max_workspace_mb=1)
    assert len(bank.names) == 4**3
    assert len(set(bank.names)) == 4**3
    states = np.zeros((2, 3, 8), dtype=np.complex128)
    states[..., 0] = 1.0
    grid = bank.expectations(states)
    assert grid.shape == (2, 64, 3)
    expected = np.asarray(
        [1.0 if set(name).issubset({"I", "Z"}) else 0.0 for name in bank.names]
    )
    np.testing.assert_allclose(grid, np.broadcast_to(expected[None, :, None], grid.shape))


def test_z_and_zz_bank_size() -> None:
    bank = PauliObservableBank.z_and_zz(4)
    assert len(bank.names) == 4 + 6
    assert bank.names[:4] == ("ZIII", "IZII", "IIZI", "IIIZ")
