from torchvision import transforms

from vial_classifier.config import ImageConfig


def define_transforms(
    image_config: ImageConfig,
) -> tuple[transforms.Compose, transforms.Compose]:
    """Return training and evaluation transforms using shared image settings."""
    image_size = image_config.image_size
    transform_mean = image_config.mean
    transform_std = image_config.std

    train_transform = transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=transform_mean, std=transform_std),
        ]
    )

    eval_transform = transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=transform_mean, std=transform_std),
        ]
    )

    return train_transform, eval_transform
