"""Train a full-frame detector from scratch or from supplied weights."""

if __package__:
    from .runner import main
else:
    from runner import main


if __name__ == "__main__":
    main(__doc__, epochs=20, freeze=0)
