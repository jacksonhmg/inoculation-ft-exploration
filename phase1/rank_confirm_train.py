"""Train a frozen recipe and evaluate its third-panel endpoint in the same GPU job."""
from phase1.rank_windows import main

if __name__ == "__main__":
    from phase1.rank_bf16_displacement import measure_current

    main(allow_third=True)
    measure_current()
