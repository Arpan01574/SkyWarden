"""Fine-tune a detector on full frames with the first 20 layers frozen."""

if __package__:
    from .runner import main
else:
    from runner import main


if __name__ == "__main__":
    main(__doc__, epochs=10, freeze=20)
