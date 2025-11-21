import torch


def get_epsilons(n: int, eps: float = 0.4, alpha: float = 7.0):
    eps = torch.tensor(eps)
    ids = torch.arange(0, n)
    epsilons = eps ** (1 + ids / (n - 1) * alpha)
    return epsilons


if __name__ == '__main__':
    epsilons_ = get_epsilons(8)
    print(epsilons_)
