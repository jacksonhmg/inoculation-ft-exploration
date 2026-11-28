"""Train a frozen recipe and evaluate its third-panel endpoint in the same GPU job."""
from phase1.rank_windows import main

if __name__ == "__main__":
    main(allow_third=True)
