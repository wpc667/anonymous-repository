"""P-CMA-ES：带投影算子的协方差矩阵自适应进化策略。

标准 (mu/mu_w, lambda)-CMA-ES，采样后通过投影算子把解映射回 BRB 参数可行域。

后端说明（本环境数值库经过实测，结论重要）：
  1) numpy.linalg.eigh 的 LAPACK 未优化 —— 66x66 需 700+ ms，不可用；
  2) scipy.linalg.eigh 在维度 >= 300 时灾难性退化 —— 753 维需 39.9 s，不可用；
  3) numpy 的 矩阵乘法 z @ B（z:(lam,d), B:(d,d)）在 d>=~700 时同样病态：
     d=503 时 0.17 ms，d=753 时暴涨到 208 ms（1200 倍），而 torch 只需 0.40 ms。
  因此本模块所有线性代数（含采样、协方差更新、特征分解）统一走 torch，
  不再使用 numpy/scipy 的 linalg 与 BLAS。
接口仍为 numpy 进出，便于与既有实验脚本兼容。
"""
import numpy as np
import torch


class PCMAES:
    def __init__(self, x0, sigma0=0.3, popsize=None, seed=0, max_bound=1.0, min_bound=0.0,
                 device="cpu", dtype=torch.float64):
        self.device = torch.device(device)
        self.dtype = dtype
        self.d = len(x0)
        self.m = torch.as_tensor(np.asarray(x0, dtype=np.float64),
                                 dtype=dtype, device=self.device).clone()
        self.sigma = float(sigma0)
        self.lam = int(popsize) if popsize else 4 + int(3 * np.log(self.d))
        self.mu = max(1, self.lam // 2)
        w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        w = w / w.sum()
        self.weights = torch.as_tensor(w, dtype=dtype, device=self.device)
        self.mueff = 1.0 / float(np.sum(w ** 2))

        self.cc = (4 + self.mueff / self.d) / (self.d + 4 + 2 * self.mueff / self.d)
        self.cs = (self.mueff + 2) / (self.d + self.mueff + 5)
        self.c1 = 2.0 / ((self.d + 1.3) ** 2 + self.mueff)
        self.cmu = min(1 - self.c1,
                       2 * (self.mueff - 2 + 1.0 / self.mueff) / ((self.d + 2) ** 2 + self.mueff))
        self.damps = 1 + 2 * max(0.0, np.sqrt((self.mueff - 1) / (self.d + 1)) - 1) + self.cs
        self.chiN = self.d ** 0.5 * (1 - 1 / (4 * self.d) + 1 / (21 * self.d ** 2))

        o = dict(dtype=dtype, device=self.device)
        self.pc = torch.zeros(self.d, **o)
        self.ps = torch.zeros(self.d, **o)
        self.C = torch.eye(self.d, **o)
        self.B = torch.eye(self.d, **o)
        self.D = torch.ones(self.d, **o)
        self.min_bound = float(min_bound)
        self.max_bound = float(max_bound)
        # 随机数用 CPU 生成器，保证同一 seed 在不同 device 下结果一致（可复现）
        self.g = torch.Generator().manual_seed(int(seed))
        self.best_f = np.inf
        self.best_x = np.asarray(x0, dtype=np.float64).copy()
        self.history = []
        self.popsize = self.lam

    def ask(self):
        """采样一代种群，返回 numpy (lam, d)。"""
        z = torch.randn(self.lam, self.d, generator=self.g, dtype=torch.float64)
        z = z.to(device=self.device, dtype=self.dtype)
        y = (z @ self.B) * self.D                    # == z @ B @ diag(D)
        x = self.m + self.sigma * y
        return torch.clamp(x, self.min_bound, self.max_bound).detach().cpu().numpy()

    def tell(self, x, f):
        f = np.asarray(f, dtype=np.float64)
        order = np.argsort(f)
        idx = order[: self.mu]
        if f[order[0]] < self.best_f:
            self.best_f = float(f[order[0]])
            self.best_x = np.asarray(x)[order[0]].astype(np.float64).copy()

        xt = torch.as_tensor(np.asarray(x), dtype=self.dtype, device=self.device)
        idt = torch.as_tensor(idx, dtype=torch.long, device=self.device)
        xsel = xt[idt]                                            # (mu, d)
        ysel = (xsel - self.m) / self.sigma                       # (mu, d)
        self.m = self.weights @ xsel

        # 累积步长演化路径
        yw = self.weights @ ysel
        # B diag(1/D) yw == B (yw / D)，避免显式构造 d x d 矩阵
        BDinv_yw = self.B @ (yw / self.D)
        self.ps = (1 - self.cs) * self.ps + np.sqrt(self.cs * (2 - self.cs) * self.mueff) * BDinv_yw
        hsig = (torch.linalg.norm(self.ps).item()
                / np.sqrt(1 - (1 - self.cs) ** (2 * (len(self.history) + 1)))
                / self.chiN) < (1.4 + 2.0 / (self.d + 1))
        self.pc = (1 - self.cc) * self.pc + hsig * np.sqrt(self.cc * (2 - self.cc) * self.mueff) * yw

        # 协方差矩阵更新
        artmp = ysel * torch.sqrt(self.weights)[:, None]
        hs_term = (1.0 - float(hsig)) * self.cc * (2 - self.cc)
        self.C = ((1 - self.c1 - self.cmu) * self.C
                  + self.c1 * (torch.outer(self.pc, self.pc) + hs_term * self.C)
                  + self.cmu * (artmp.T @ artmp))
        self.C = torch.triu(self.C) + torch.triu(self.C, 1).T
        try:
            evals, B = torch.linalg.eigh(self.C)
            evals = evals.clamp(min=1e-14)
            self.C = (B * evals) @ B.T          # 对称化，抑制数值漂移
            self.B = B
            self.D = torch.sqrt(evals)
        except Exception:
            pass

        # 步长自适应
        self.sigma *= float(np.exp((self.cs / self.damps)
                                   * (torch.linalg.norm(self.ps).item() / self.chiN - 1)))
        self.sigma = float(np.clip(self.sigma, 1e-12, 10.0))
        self.history.append(self.best_f)
        return self.best_f

    def run(self, fitness_fn, max_gen=200, tol=1e-10, patience=40, verbose=False):
        """fitness_fn(x_matrix) -> 目标值数组(越小越好)。"""
        no_improve = 0
        prev = np.inf
        for gen in range(max_gen):
            x = self.ask()
            f = np.asarray(fitness_fn(x), dtype=np.float64)
            cur = self.tell(x, f)
            if verbose and (gen % 20 == 0 or gen == max_gen - 1):
                print(f"  gen {gen:4d}  best={cur:.6f}  sigma={self.sigma:.4f}")
            if prev - cur < tol:
                no_improve += 1
            else:
                no_improve = 0
            prev = cur
            if no_improve >= patience:
                break
        return self.best_x, self.best_f
