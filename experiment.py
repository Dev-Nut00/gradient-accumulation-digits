"""고정된 32장 단위로 배치 학습과 기울기 누적을 비교한다. CPU 전용."""
import argparse
import copy
import csv
import json
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn

SEED = 42
WINDOW = 32
EPOCHS = 5
RUN = Path("runs")
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


def data():
    digits = load_digits()
    x = torch.tensor(digits.images.reshape(-1, 64), dtype=torch.float32) / 16.0
    y = torch.tensor(digits.target, dtype=torch.long)
    train, test = train_test_split(
        np.arange(len(y)), train_size=1280, stratify=digits.target, random_state=42
    )
    assert len(train) == 1280 and len(test) == 517
    assert not np.intersect1d(train, test).size
    # 인덱스를 한 번만 분할한다. 이후 셔플 없이 매 에포크 같은 순서로 읽는다.
    return x[train], y[train], x[test], y[test], train, test


def model():
    return nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10)).cpu().float()


def restart(initial):
    net = model()
    net.load_state_dict(initial)
    opt = torch.optim.SGD(net.parameters(), lr=0.1, momentum=0.0)
    return net, opt


def train32(net, opt, x, y, micro, accumulate):
    """32장을 처리한다. 각 step은 정확히 accumulate개 묶음을 반영한다."""
    assert len(x) == len(y) == WINDOW
    assert micro > 0 and accumulate > 0 and WINDOW % (micro * accumulate) == 0
    criterion = nn.CrossEntropyLoss(reduction="mean")
    steps, loss_sum = 0, 0.0
    net.train()
    for start in range(0, WINDOW, micro * accumulate):
        opt.zero_grad(set_to_none=True)
        for j in range(accumulate):
            i = start + j * micro
            logits = net(x[i:i + micro])
            loss = criterion(logits, y[i:i + micro])
            (loss / accumulate).backward()
            loss_sum += loss.item() * micro
        opt.step()
        steps += 1
    return steps, loss_sum


def train(initial, x, y, micro, accumulate):
    net, opt = restart(initial)
    steps, history = 0, []
    assert len(x) % WINDOW == 0
    for epoch in range(1, EPOCHS + 1):
        total = 0.0
        for i in range(0, len(x), WINDOW):
            count, loss_sum = train32(
                net, opt, x[i:i + WINDOW], y[i:i + WINDOW], micro, accumulate
            )
            steps += count
            if epoch == 1 and i == 0:
                first = net[0].weight.detach().clone()
                first_steps = steps
            total += loss_sum
        history.append(dict(epoch=epoch, steps=steps, train_loss=total / len(x)))
    return net, first, first_steps, steps, history


@torch.no_grad()
def correct_count(net, x, y):
    net.eval()
    # 세 방법의 평가 단위도 동일하게 8장으로 제한한다. 마지막 5장도 포함한다.
    return sum(int((net(a).argmax(1) == b).sum())
               for a, b in zip(x.split(8), y.split(8)))


def distance(w, ref):
    return (w - ref).abs().max().item()


def save_csv(filename, rows):
    with (RUN / filename).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def baseline():
    print("사전 예측 | C가 A에 가장 가깝다. 같은 가중치에서 네 기울기를 평균한다.", flush=True)
    RUN.mkdir(exist_ok=True)
    x, y, xt, yt, order, test = data()
    torch.manual_seed(SEED)
    initial = copy.deepcopy(model().state_dict())
    config = {"A": (32, 1), "B": (8, 1), "C": (8, 4)}
    trained = {k: train(initial, x, y, *params) for k, params in config.items()}
    ref_net, ref, *_ = trained["A"]
    rows, curves = [], []
    print("방법   첫32장 step     max|ΔW|     총 step    정답 수     정확도")
    for k, (net, first, first_steps, steps, history) in trained.items():
        correct = correct_count(net, xt, yt)
        delta = distance(first, ref)
        acc = 100 * correct / len(yt)
        print(f" {k}         {first_steps}       {delta:.6e}    {steps:4d}     "
              f"{correct}/{len(yt)}    {acc:.2f}%")
        rows.append(dict(method=k, micro=config[k][0], accumulate=config[k][1],
                         steps32=first_steps, max_abs_diff32=delta, steps=steps,
                         correct=correct, test_size=len(yt), accuracy_pct=acc,
                         final_max_abs_diff=distance(net[0].weight, ref_net[0].weight)))
        curves.extend(dict(method=k, **r) for r in history)
    save_csv("results.csv", rows)
    save_csv("history.csv", curves)
    np.savez(RUN / "reference.npz", **{k: v.numpy() for k, v in initial.items()},
             **{"W_" + k: run[1].numpy() for k, run in trained.items()},
             train=order, test=test)
    info = dict(torch=torch.__version__, numpy=np.__version__, sklearn=sklearn.__version__,
                seed=SEED, device="cpu", dtype="float32", threads=torch.get_num_threads(),
                first32=order[:32].tolist())
    (RUN / "settings.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return rows


def demo(micro):
    """기본 실행이 남긴 초기 상태와 순서를 불러온 뒤 32장만 다시 처리한다."""
    if micro not in (4, 8):
        raise ValueError("시연에서는 4 또는 8을 선택하세요.")
    file = RUN / "reference.npz"
    if not file.is_file():
        raise FileNotFoundError("먼저 baseline() 또는 python experiment.py 를 실행하세요.")
    x, y, _, _, order, test = data()
    with np.load(file, allow_pickle=False) as stored:
        if not (np.array_equal(order, stored["train"]) and np.array_equal(test, stored["test"])):
            raise ValueError("샘플 순서가 다릅니다. 기본 실험을 같은 환경에서 다시 실행하세요.")
        initial = {k: torch.from_numpy(stored[k]) for k in model().state_dict()}
        ref = torch.from_numpy(stored["W_A"])
    net, opt = restart(initial)
    accumulate = WINDOW // micro
    steps, _ = train32(net, opt, x[:WINDOW], y[:WINDOW], micro, accumulate)
    delta = distance(net[0].weight, ref)
    print(f"입력 {micro}장 × {accumulate}묶음 | 평균 손실 / {accumulate} | 처음 32장만")
    print(f"optimizer.step() = {steps}회")
    print(f"max|W_A - W_demo| = {delta:.6e}")
    row = dict(micro=micro, accumulate=accumulate, steps32=steps, max_abs_diff32=delta)
    save_csv(f"demo{micro}.csv", [row])
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", type=int, choices=(4, 8), help="첫 32장만 다시 실행")
    args = parser.parse_args()
    if args.demo is None:
        baseline()
    else:
        demo(args.demo)
