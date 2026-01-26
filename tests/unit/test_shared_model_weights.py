import torch
import torch.nn as nn

from brl.runner.components import SharedModelWeights


def test_shared_model_weights_version_sync():
    model = nn.Linear(3, 2, bias=False)
    server = SharedModelWeights(model)
    initial_version = server.version

    with torch.no_grad():
        for param in model.parameters():
            param.add_(1.0)

    server.update_weights(model)
    updated_version = server.version
    assert updated_version == initial_version + 1

    new_model = nn.Linear(3, 2, bias=False)
    loaded_version = server.load_weights(new_model)
    assert loaded_version == updated_version
    assert torch.allclose(
        dict(new_model.named_parameters())["weight"],
        dict(model.named_parameters())["weight"],
    )
