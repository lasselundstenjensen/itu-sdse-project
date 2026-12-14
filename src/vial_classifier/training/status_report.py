def print_training_summary(
    train_loader,
    val_loader,
    test_loader,
    optimal_threshold: float,
    test_results: dict,
    model_name: str | None = None,
    model_version: str | None = None,
) -> None:
    print("\n" + "=" * 50)
    print("TRAINING JOB COMPLETE")
    print("=" * 50)

    print("\nSummary:")
    print(f"  Training samples: {len(train_loader.dataset)}")
    print(f"  Validation samples: {len(val_loader.dataset)}")
    print(f"  Test samples: {len(test_loader.dataset)}")
    print(f"  Optimal threshold: {optimal_threshold:.4f}")
    print(f"  Test F1-score: {test_results['f1_score']:.4f}")

    if model_name is not None and model_version is not None:
        print(f"  Registered model: {model_name} version {model_version} (Staging)")
