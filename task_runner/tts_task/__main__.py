from pathlib import Path
import sys


def load_pipeline():
    # The original recipe uses sibling imports and is hashed by existing runs.
    sys.path.insert(0, str(Path(__file__).resolve().with_name("recipe")))
    try:
        import pipeline

        return pipeline
    finally:
        sys.path.pop(0)


if __name__ == "__main__":
    load_pipeline().main()
