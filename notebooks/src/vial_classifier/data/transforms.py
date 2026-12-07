# define_transforms reuse build_inference_transform for evaluation so 
# the serving and evaluation preprocessing stay identical

from torchvision import transforms
from vial_classifier.config import ImageConfig


def build_inference_transform(
    image_config: ImageConfig,
) -> transforms.Compose:
    """Build deterministic preprocessing for evaluation and serving."""
    return transforms.Compose(
        [
            transforms.Resize(image_config.image_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=image_config.transform_mean,
                std=image_config.transform_std,
            ),
        ]
    )


def define_transforms(
    image_config: ImageConfig,
) -> tuple[transforms.Compose, transforms.Compose]:
    """Return training and evaluation transforms using shared image settings."""
    train_transform = transforms.Compose(
        [
            transforms.Resize(image_config.image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=image_config.transform_mean,
                std=image_config.transform_std,
            ),
        ]
    )

    # same in serving: evaluation and inference use no random augmentation
    eval_transform = build_inference_transform(image_config)

    return train_transform, eval_transform

'''
Added build_inference_transform(image_config) as a named helper. 
It contains the deterministic resize, tensor conversion, and normalization 
steps so the serving wrapper can use them directly

Changed define_transforms to call that helper for eval_transform, 
rather than defining the evaluation steps inline. The resulting evaluation 
transform is the same as in your original code; this just avoids duplicating 
it and helps keep serving preprocessing consistent

Used image_config.image_size, .mean, and .std directly instead of assigning 
them to local variables. This is equivalent behavior, just a little shorter



'''