import numpy as np
import torch


def compute_baseline_statistics(
    model,
    data_loader,
    device,
    feature_layer="fc1",
    threshold=0.5,
):
    # Compute baseline statistics for drift detection from a dataset
    print("\nComputing baseline statistics for drift detection...")
    print(f"Feature layer: {feature_layer}")

    model.eval()

    image_means = []
    image_stds = []
    class_counts = {0: 0, 1: 0}
    prediction_counts = {0: 0, 1: 0}
    confidences = []
    all_embeddings = []

    if not hasattr(model, feature_layer):
        raise ValueError(f"Model does not have layer '{feature_layer}'")

    feature_extractor = getattr(model, feature_layer)

    embeddings = []

    def embedding_hook(module, input, output):
        embeddings.append(output.detach().cpu().numpy())

    handle = feature_extractor.register_forward_hook(embedding_hook)

    try:
        with torch.no_grad():
            for images, labels in data_loader:
                images = images.to(device)
                labels = labels.float().to(device).view(-1, 1)

                logits = model(images)
                probs = torch.sigmoid(logits).cpu().numpy().flatten()
                preds = (probs >= threshold).astype(int)

                batch_mean = images.mean(dim=(0, 2, 3)).cpu().numpy()
                batch_std = images.std(dim=(0, 2, 3)).cpu().numpy()

                image_means.append(batch_mean)
                image_stds.append(batch_std)

                for label in labels.cpu().numpy().flatten():
                    class_counts[int(label)] += 1

                for pred in preds:
                    prediction_counts[int(pred)] += 1

                confidences.extend(probs)

                if embeddings:
                    all_embeddings.extend(embeddings)
                    embeddings.clear()

        if not image_means:
            raise ValueError("Cannot compute baseline statistics from an empty data loader.")

        image_means = np.array(image_means)
        image_stds = np.array(image_stds)

        baseline_stats = {
            "image_statistics": {
                "mean_r": float(np.mean(image_means[:, 0])),
                "mean_g": float(np.mean(image_means[:, 1])),
                "mean_b": float(np.mean(image_means[:, 2])),
                "std_r": float(np.mean(image_stds[:, 0])),
                "std_g": float(np.mean(image_stds[:, 1])),
                "std_b": float(np.mean(image_stds[:, 2])),
            },
            "class_distribution": {
                "class_0_count": class_counts[0],
                "class_1_count": class_counts[1],
                "total": class_counts[0] + class_counts[1],
            },
            "prediction_distribution": {
                "pred_0_count": prediction_counts[0],
                "pred_1_count": prediction_counts[1],
                "total": prediction_counts[0] + prediction_counts[1],
            },
            "confidence_statistics": {
                "mean": float(np.mean(confidences)),
                "std": float(np.std(confidences)),
                "min": float(np.min(confidences)),
                "max": float(np.max(confidences)),
            },
            "embedding_statistics": {
                "mean": [],
                "std": [],
            },
        }

        if all_embeddings:
            all_embeddings_array = np.concatenate(all_embeddings, axis=0)
            embedding_mean = np.mean(all_embeddings_array, axis=0)
            embedding_std = np.std(all_embeddings_array, axis=0)

            baseline_stats["embedding_statistics"] = {
                "mean": embedding_mean.tolist(),
                "std": embedding_std.tolist(),
                "shape": int(all_embeddings_array.shape[1]),
            }

        print("Baseline statistics computed:")
        print(
            f"  Class distribution: "
            f"0={class_counts[0]}, 1={class_counts[1]}"
        )
        print(
            "  Confidence mean: "
            f"{baseline_stats['confidence_statistics']['mean']:.4f}"
        )

        if all_embeddings:
            print(
                "  Embedding shape: "
                f"{baseline_stats['embedding_statistics']['shape']}"
            )

        return baseline_stats

    finally:
        handle.remove()
