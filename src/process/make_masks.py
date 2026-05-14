import sys

from inkdrop_pipeline import main


if __name__ == '__main__':
    main(['make-masks', *sys.argv[1:]])