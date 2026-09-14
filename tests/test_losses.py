import torch

from matra_genoa.decoder import amt_loss, masked_accuracy


def test_amt_loss_ignores_infinite_targets():
    loss = amt_loss(
        val_true=torch.tensor([[1.0, float("inf")]]),
        val_pred=torch.tensor([[2.0, 8.0]]),
    )
    assert float(loss) == 1.0


def test_masked_accuracy_ignores_padding_token():
    labels = torch.tensor([[1, 0]])
    logits = torch.tensor([[[0.0, 1.0], [1.0, 0.0]]])
    assert float(masked_accuracy(labels, logits)) == 1.0
