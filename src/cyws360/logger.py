import logging
from cyws360 import DEBUG


def get_logger(logger_name: str='dchan', debug: bool = False,
               format: str = '%(asctime)s - %(name)s - %(levelname)s - %(message)s') -> logging.Logger:

    logger = logging.getLogger(name=logger_name)
    ch = logging.StreamHandler()
    debug = DEBUG if DEBUG else debug
    if debug:
        ch.setLevel(logging.DEBUG)
        logger.setLevel(logging.DEBUG)
    else:
        ch.setLevel(logging.INFO)
        logger.setLevel(logging.INFO)

    # create formatter
    formatter = logging.Formatter(format)
    # add formatter to ch
    ch.setFormatter(formatter)
    # add ch to logger
    logger.addHandler(ch)
    return logger