import sys

from deepsurvey_bench.cli import main

if __name__ == "__main__":
    main(["agreement", *sys.argv[1:]])
