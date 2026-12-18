"""재현성 점검. 임시 폴더에서 새로 실행하므로 기존 runs/를 바꾸지 않는다."""
import os
from contextlib import chdir
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

import experiment as ex


def verify():
    # 학습 루프의 수동 카운터와 별개로 실제 SGD 호출 횟수를 기록한다.
    seen = []
    original = torch.optim.SGD.step

    def record(optimizer, *args, **kwargs):
        seen.append(id(optimizer))
        return original(optimizer, *args, **kwargs)

    with patch.object(torch.optim.SGD, "step", record):
        rows = ex.baseline()
        assert len(seen) == 1200
        assert [r["steps"] for r in rows] == [200, 800, 200]
        assert [r["steps32"] for r in rows] == [1, 4, 1]
        assert all(r["test_size"] == 517 for r in rows)
        assert rows[0]["correct"] == rows[2]["correct"]
        assert rows[1]["max_abs_diff32"] > 1e-5
        assert rows[2]["max_abs_diff32"] < 1e-6
        assert rows[2]["final_max_abs_diff"] < 1e-5
        for size in (8, 4):
            seen.clear()
            result = ex.demo(size)
            assert len(seen) == result["steps32"] == 1
            assert result["accumulate"] * size == 32
            assert result["max_abs_diff32"] < 1e-6

    # 독립적으로 첫 32장의 평균 손실을 미분하고 SGD 식을 직접 적용한다.
    x, y, _, _, train, test = ex.data()
    with np.load("runs/reference.npz", allow_pickle=False) as saved:
        assert np.array_equal(train, saved["train"])
        assert np.array_equal(test, saved["test"])
        net = ex.model()
        net.load_state_dict({k: torch.from_numpy(saved[k]) for k in net.state_dict()})
        w = net[0].weight
        loss = torch.nn.functional.cross_entropy(net(x[:32]), y[:32])
        grad, = torch.autograd.grad(loss, w)
        expected = (w - 0.1 * grad).detach().numpy()
        for label in ("A", "C"):
            np.testing.assert_allclose(saved["W_" + label], expected, atol=1e-7, rtol=0)
        for label, row in zip("ABC", rows):
            diff = np.abs(saved["W_" + label] - saved["W_A"]).max()
            assert float(diff) == row["max_abs_diff32"]
    print("PASS | 분할 순서, SGD 호출 수, 첫 갱신 식, 누적 결과 확인")


if __name__ == "__main__":
    with TemporaryDirectory(dir=os.getcwd()) as folder, chdir(folder):
        verify()
