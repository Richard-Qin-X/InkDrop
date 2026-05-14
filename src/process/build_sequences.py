import sys

from inkdrop_pipeline import main


if __name__ == '__main__':
    main(['build-sequences', *sys.argv[1:]])