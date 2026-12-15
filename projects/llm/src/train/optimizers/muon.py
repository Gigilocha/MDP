from .registry import register_optimizer
import torch


"""
Заметка:
    Ортогонализация матрицы через итерацию Ньютона-Шульца (5 шагов по умолчанию).
    Быстрее и дешевле честного SVD, даёт приближение к ближайшей ортогональной матрице.
    Коэффициенты (a, b, c) — стандартные квинтические коэффициенты из референса Muon,
    подобранные так, чтобы итерация сходилась за минимум шагов без переполнения.
"""


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    assert G.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315

    X = G.to(dtype=torch.bfloat16 if G.is_cuda else torch.float32)
    X = X / (X.norm() + eps)

    # Итерация устойчивее для "высоких" матриц (строк больше, чем столбцов) —
    # если наоборот, транспонируем на время итерации и обратно в конце
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T

    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X

    if transposed:
        X = X.T

    return X.to(dtype=G.dtype)


# Оптимизатор Muon: момент + ортогонализация направления обновления
@register_optimizer("muon")
class Muon(torch.optim.Optimizer):
    def __init__(
        self,
        params,
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.0,
        ns_steps: int = 5,
    ):
        defaults = dict(lr=lr, momentum=momentum, nesterov=nesterov, weight_decay=weight_decay, ns_steps=ns_steps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            weight_decay = group["weight_decay"]
            ns_steps = group["ns_steps"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad

                # Decoupled weight decay (как в AdamW) — не мешается с градиентом до момента
                if weight_decay != 0:
                    p.data.mul_(1 - lr * weight_decay)

                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(grad)
                buf = state["momentum_buffer"]
                buf.mul_(momentum).add_(grad)

                # Nesterov: используем "предсказанный" момент, а не сам буфер
                update_grad = grad.add(buf, alpha=momentum) if group["nesterov"] else buf

                u = zeropower_via_newtonschulz5(update_grad, steps=ns_steps)

                # Масштаб под форму матрицы: без этого шаг обновления по норме
                # непропорционально различался бы между "широкими" и "высокими" весами
                scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                p.data.add_(u, alpha=-lr * scale)

        return loss