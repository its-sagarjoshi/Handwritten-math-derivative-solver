import torch
from app import SymbolNetV2, model, idx_to_class


def test_checkpoint_loads_into_symbolnet():
    loaded_model = SymbolNetV2(num_classes=len(idx_to_class))
    checkpoint = torch.load("best.pth", map_location="cpu", weights_only=False)
    loaded_model.load_state_dict(checkpoint["model_state"])
    loaded_model.eval()
    assert loaded_model is not None


def test_forward_pass_output_shape():
    dummy_input = torch.randn(1, 1, 128, 128)
    with torch.no_grad():
        output = model(dummy_input)
    assert output.shape == (1, len(idx_to_class))