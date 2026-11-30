# Tests for the training step. They use a few random 64x64 "images" instead of
# the real data, so they run in seconds on the CPU (locally and in GitHub Actions).

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from src.modeling.model import SimpleCNN
from src.modeling.train import calculate_image_statistics, save_checkpoint, train_cnn_model

CPU = torch.device("cpu")


class FakeVialDataset(Dataset):
    """Random images with fixed labels. Has .labels like GlassVialDataset."""

    def __init__(self, labels, seed=0):
        generator = torch.Generator().manual_seed(seed)
        self.images = torch.randn(len(labels), 3, 64, 64, generator=generator)
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.images[idx], self.labels[idx]


def make_loaders():
    train = FakeVialDataset([0, 1, 1, 1, 0, 1, 1, 1], seed=0)
    val = FakeVialDataset([0, 1, 1, 1], seed=1)
    return DataLoader(train, batch_size=4, shuffle=True), DataLoader(val, batch_size=4)


def test_train_returns_model_and_history():
    train_loader, val_loader = make_loaders()

    model, history = train_cnn_model(train_loader, val_loader, num_epochs=2, device=CPU)

    assert isinstance(model, SimpleCNN)
    assert 1 <= len(history["train_loss"]) <= 2
    assert len(history["train_loss"]) == len(history["val_f1_macro"])
    assert 0.0 <= history["best_val_f1_macro"] <= 1.0


def test_training_is_reproducible():
    # Same seed -> same weights. This is what lets us compare against docs/baseline.md.
    first, _ = train_cnn_model(*make_loaders(), num_epochs=2, device=CPU, random_seed=42)
    second, _ = train_cnn_model(*make_loaders(), num_epochs=2, device=CPU, random_seed=42)

    for key, value in first.state_dict().items():
        assert torch.equal(value, second.state_dict()[key]), key


def test_training_changes_the_weights():
    train_loader, val_loader = make_loaders()
    torch.manual_seed(42)
    untrained = SimpleCNN().state_dict()

    model, _ = train_cnn_model(train_loader, val_loader, num_epochs=1, device=CPU, random_seed=42)

    # weights start from the same seed, so any difference comes from training
    assert not torch.equal(untrained["fc2.weight"], model.state_dict()["fc2.weight"])


def test_early_stopping():
    # With learning rate 0 the model never improves, so training stops long before 10 epochs
    train_loader, val_loader = make_loaders()

    _, history = train_cnn_model(
        train_loader, val_loader, num_epochs=10, learning_rate=0.0, device=CPU, early_stop_patience=2
    )

    assert len(history["val_loss"]) < 10


def test_checkpoint_can_be_loaded(tmp_path):
    model = SimpleCNN()
    path = tmp_path / "model.pth"

    save_checkpoint(model, threshold=0.3, path=path)

    checkpoint = torch.load(path, weights_only=False)
    assert checkpoint["threshold"] == 0.3
    assert checkpoint["input_shape"] == (3, 64, 64)
    restored = SimpleCNN()
    restored.load_state_dict(checkpoint["model_state_dict"])
    assert torch.equal(restored.fc2.weight, model.fc2.weight)


def test_image_statistics():
    # channel 0 is all 1s, channel 1 all 2s, channel 2 all 3s
    images = torch.stack([torch.full((8, 8), float(c)) for c in (1, 2, 3)]).repeat(4, 1, 1, 1)
    loader = [(images, torch.zeros(4))]

    stats = calculate_image_statistics(loader)

    assert stats["mean"] == pytest.approx([1.0, 2.0, 3.0])
    assert stats["std"] == pytest.approx([0.0, 0.0, 0.0])
    assert stats["total_samples"] == 4
