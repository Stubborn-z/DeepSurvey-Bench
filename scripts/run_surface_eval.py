import sys

from deepsurvey_bench.cli import main

if __name__ == "__main__":
    main(["surface", *sys.argv[1:]])
