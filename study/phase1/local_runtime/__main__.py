"""Worker process with only the public file-backed adapters on its import path."""
from phase1.local import main

if __name__ == "__main__":
    main(worker=True)
