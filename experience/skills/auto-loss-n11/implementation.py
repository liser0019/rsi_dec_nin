def loss(pred, labels):
    import torch
    import torch.nn.functional as F
    V = pred.size(-1)
    logits = pred.reshape(-1, V).float()
    target = labels.reshape(-1)
    return F.cross_entropy(logits, target, reduction='sum', ignore_index=-100)