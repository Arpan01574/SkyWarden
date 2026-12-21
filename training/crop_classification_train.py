"""Fine-tune a detector on full-image boxes from pre-cropped images."""

if __package__:
    from .runner import main
else:
    from runner import main


if __name__ == "__main__":
    main(__doc__, epochs=10, freeze=20)
