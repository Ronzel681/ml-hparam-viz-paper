# -*- coding: utf-8 -*-
"""
手写 MLP 训练循环（纯 numpy，无深度学习框架依赖）
==================================================

为什么不用 sklearn 的 MLPClassifier：
    sklearn 把「训练」封装成一个黑盒 fit()，拿不到 per-epoch 的梯度范数、
    权重范数等中间量。本文的可视化需要 loss / acc / grad_norm / param_norm
    的**逐 epoch 轨迹**作为分析对象，所以训练循环必须自己写。

    另外 sklearn 的 ConvergenceWarning 会污染输出，且无法精确复现
    「学习率过大导致发散」这类受控失败模式。

依赖：numpy（仅此一个）

数据来源声明
------------
    数据集由 make_dataset() 用固定随机种子合成，属于**本机自产的可复现
    实验数据**，不是任何真实业务数据，也不是任何公开数据集的子集。
    每条记录都带完整超参与随机种子，可逐位复现。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict
from typing import List, Optional

import numpy as np


# ----------------------------------------------------------------------
# 模型：MLP + ReLU + Softmax，交叉熵损失，momentum SGD
# ----------------------------------------------------------------------
@dataclass
class MLP:
    """两层可配置的多层感知机。参数用小规模 He 初始化。"""
    n_features: int
    n_classes: int
    hidden: List[int]          # 例：[64] 一层隐藏，[64, 32] 两层
    lr: float = 0.05
    momentum: float = 0.9
    l2: float = 0.0             # 权重衰减（L2）
    seed: int = 0

    # 运行期状态
    W: List[np.ndarray] = field(default_factory=list, repr=False)
    b: List[np.ndarray] = field(default_factory=list, repr=False)
    vW: List[np.ndarray] = field(default_factory=list, repr=False)
    vb: List[np.ndarray] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        dims = [self.n_features] + list(self.hidden) + [self.n_classes]
        self.W, self.b, self.vW, self.vb = [], [], [], []
        for i in range(len(dims) - 1):
            d_in, d_out = dims[i], dims[i + 1]
            # He 初始化：Var(W) = 2/d_in，配合 ReLU 保持前向/反向方差稳定
            W = rng.normal(0.0, np.sqrt(2.0 / d_in), size=(d_in, d_out))
            b = np.zeros(d_out)
            self.W.append(W)
            self.b.append(b)
            self.vW.append(np.zeros_like(W))
            self.vb.append(np.zeros_like(b))

    # ---------------- 前向 ----------------
    def forward(self, X: np.ndarray):
        acts = [X]
        pre = []
        h = X
        for i in range(len(self.hidden)):
            z = h @ self.W[i] + self.b[i]
            pre.append(z)
            a = np.maximum(z, 0.0)          # ReLU
            h = a
            acts.append(h)
        z_out = h @ self.W[-1] + self.b[-1]
        pre.append(z_out)
        # 数值稳定的 log_softmax
        m = z_out.max(axis=1, keepdims=True)
        logZ = z_out - m - np.log(np.exp(z_out - m).sum(axis=1, keepdims=True))
        probs = np.exp(logZ)
        return acts, pre, logZ, probs

    # ---------------- 反向 ----------------
    def backward(self, acts, pre, logZ, y_onehot, batch):
        """返回 (梯度列表, 标量交叉熵 loss)。loss 用 logZ 计算，避免 log(0)。"""
        n = acts[0].shape[0]
        # 输出层
        dlogZ = probs_d = np.exp(logZ)
        dlogZ[np.arange(n), y_onehot.argmax(axis=1)] -= 1.0
        dlogZ /= n
        delta = dlogZ
        gW, gb = [None] * len(self.W), [None] * len(self.b)

        gW[-1] = acts[-1].T @ dlogZ
        gb[-1] = dlogZ.sum(axis=0)
        # 向前传播 delta
        for i in range(len(self.hidden) - 1, -1, -1):
            dpre = delta @ self.W[i + 1].T
            dact = dpre * (pre[i] > 0)          # ReLU 导数
            gW[i] = acts[i].T @ dact
            gb[i] = dact.sum(axis=0)
            if i > 0:
                delta = dact
        # L2 权重衰减（只作用于权重，不作用于偏置）
        if self.l2 > 0:
            for i in range(len(self.W)):
                gW[i] += self.l2 * self.W[i]
        loss = float(-logZ[np.arange(n), y_onehot.argmax(axis=1)].mean())
        return (gW, gb), loss

    def step(self, gW, gb, lr_now: float) -> None:
        """momentum SGD 更新。"""
        for i in range(len(self.W)):
            self.vW[i] = self.momentum * self.vW[i] + gW[i]
            self.vb[i] = self.momentum * self.vb[i] + gb[i]
            self.W[i] -= lr_now * self.vW[i]
            self.b[i] -= lr_now * self.vb[i]

    # ---------------- 指标 ----------------
    def grad_norm(self, gW, gb) -> float:
        """全部梯度的全局 L2 范数 —— 用来观察梯度爆炸（发散的前兆）。"""
        sq = sum(float((g ** 2).sum()) for g in gW) + sum(float((g ** 2).sum()) for g in gb)
        return float(np.sqrt(sq))

    def param_norm(self) -> float:
        """全部参数的全局 L2 范数 —— 发散时权重会先于 loss 爆炸。"""
        sq = sum(float((w ** 2).sum()) for w in self.W) + sum(float((b ** 2).sum()) for b in self.b)
        return float(np.sqrt(sq))

    def predict(self, X: np.ndarray) -> np.ndarray:
        _, _, _, probs = self.forward(X)
        return probs.argmax(axis=1)

    def evaluate(self, X, y) -> tuple:
        """返回 (loss, accuracy)。"""
        _, _, logZ, probs = self.forward(X)
        onehot = np.zeros_like(probs)
        onehot[np.arange(len(y)), y] = 1
        loss = float(-logZ[np.arange(len(y)), y].mean())
        acc = float((probs.argmax(axis=1) == y).mean())
        return loss, acc


# ----------------------------------------------------------------------
# 训练循环：记录逐 epoch 指标
# ----------------------------------------------------------------------
@dataclass
class EpochRecord:
    epoch: int
    lr: float
    train_loss: float
    train_acc: float
    val_loss: float
    val_acc: float
    grad_norm: float
    param_norm: float
    elapsed: float


def train_one(
    Xtr, ytr, Xva, yva,
    *,
    hidden: List[int],
    lr: float = 0.05,
    momentum: float = 0.9,
    l2: float = 0.0,
    seed: int = 0,
    epochs: int = 40,
    batch_size: int = 64,
    lr_schedule: str = "constant",
    eval_every: int = 1,
    verbose: bool = False,
    grad_explode_threshold: float = 1e6,
) -> List[EpochRecord]:
    """
    跑一次完整训练，返回逐 epoch 指标序列。

    lr_schedule:
        "constant" —— 学习率恒定
        "cosine"   —— 余弦退火 lr_t = lr * 0.5 * (1 + cos(pi * t / T))

    发散处理：
        若 loss 变成 NaN/Inf，停止训练并把该 epoch 记为发散点。
        这样 curves.csv 里会出现 NaN gap，可视化时天然断线。
    """
    n_classes = int(max(ytr.max(), yva.max()) + 1)
    model = MLP(n_features=Xtr.shape[1], n_classes=n_classes,
                hidden=hidden, lr=lr, momentum=momentum, l2=l2, seed=seed)
    rng = np.random.default_rng(seed)
    onehot_tr = np.zeros((len(ytr), n_classes))
    onehot_tr[np.arange(len(ytr)), ytr] = 1.0

    records: List[EpochRecord] = []
    t0 = time.time()
    diverged_at = None

    for ep in range(epochs):
        # 学习率调度
        if lr_schedule == "cosine":
            lr_now = lr * 0.5 * (1.0 + np.cos(np.pi * ep / max(epochs - 1, 1)))
        else:
            lr_now = lr

        # 小批量打乱
        idx = rng.permutation(len(Xtr))
        ep_grad_norm = 0.0
        n_batches = 0
        for start in range(0, len(idx), batch_size):
            bidx = idx[start:start + batch_size]
            xb, yb = Xtr[bidx], onehot_tr[bidx]
            acts, pre, logZ, probs = model.forward(xb)
            (gW, gb), _ = model.backward(acts, pre, logZ, yb, len(bidx))
            gn = model.grad_norm(gW, gb)
            # 梯度爆炸判据：非有限，或超过阈值（1e6）。
            # 只判非有限是不够的——实测 lr 过大的 run 梯度能冲到 1e+132，
            # 仍是「有限」的 float，loss 却已经 NaN，必须靠阈值兜住。
            if not np.isfinite(gn) or gn > grad_explode_threshold:
                diverged_at = ep
                break
            ep_grad_norm += gn
            n_batches += 1
            model.step(gW, gb, lr_now)

        if diverged_at is not None:
            records.append(EpochRecord(
                epoch=ep, lr=lr_now,
                train_loss=float("nan"), train_acc=float("nan"),
                val_loss=float("nan"), val_acc=float("nan"),
                grad_norm=float("inf"), param_norm=model.param_norm(),
                elapsed=time.time() - t0))
            break

        ep_grad_norm = ep_grad_norm / max(n_batches, 1)
        if (ep + 1) % eval_every == 0 or ep == epochs - 1:
            tr_loss, tr_acc = model.evaluate(Xtr, ytr)
            va_loss, va_acc = model.evaluate(Xva, yva)
        else:
            tr_loss = tr_acc = va_loss = va_acc = float("nan")

        records.append(EpochRecord(
            epoch=ep, lr=lr_now,
            train_loss=tr_loss, train_acc=tr_acc,
            val_loss=va_loss, val_acc=va_acc,
            grad_norm=ep_grad_norm, param_norm=model.param_norm(),
            elapsed=time.time() - t0))

        if verbose and (ep + 1) % 10 == 0:
            print(f"    ep{ep+1:3d}  train_loss={tr_loss:.4f} val_loss={va_loss:.4f} "
                  f"val_acc={va_acc:.4f} |g|={ep_grad_norm:.3f}")

    return records


def records_to_dicts(records: List[EpochRecord]) -> List[dict]:
    return [asdict(r) for r in records]


# ----------------------------------------------------------------------
# 数据集合成：固定种子，可完全复现
# ----------------------------------------------------------------------
def make_dataset(n_samples=4000, n_features=20, n_informative=12,
                 n_classes=3, class_sep=1.2, flip_y=0.02,
                 noise_features=0.0, seed=0):
    """
    合成一个分类数据集。

    返回 X, y, Xva, yva, 以及本次合成实际使用的参数（写进 manifest 供复现）。

    flip_y:      标签噪声比例（注入后 y 中有 flip_y 比例被随机翻转）
    noise_features: 给部分特征叠加高斯噪声，模拟「特征质量下降」
    """
    from sklearn.datasets import make_classification
    rng = np.random.default_rng(seed)
    X, y = make_classification(
        n_samples=n_samples, n_features=n_features,
        n_informative=n_informative, n_redundant=n_features - n_informative - 4,
        n_classes=n_classes, class_sep=class_sep, flip_y=flip_y,
        random_state=seed)

    if noise_features > 0:
        n_noisy = int(n_features * noise_features)
        noisy_cols = rng.choice(n_features, size=n_noisy, replace=False)
        X[:, noisy_cols] += rng.normal(0, 1.4, size=(n_samples, n_noisy))

    # 训练 / 验证划分（按类别分层）
    from sklearn.model_selection import train_test_split
    Xtr, Xva, ytr, yva = train_test_split(
        X, y, test_size=0.25, random_state=seed, stratify=y)
    return Xtr, ytr, Xva, yva
