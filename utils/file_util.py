import os
import pickle
from datetime import datetime
from pathlib import Path
from typing import Union

import pandas as pd


def save(variable, filename):
    with open(filename, "wb") as c_file:
        pickle.dump(variable, c_file, protocol=4)


def load(filename):
    with open(filename, "rb+") as d_file:
        return pickle.load(d_file)


def save_csv(result, filename, columns=None):
    df = pd.DataFrame(result, columns=columns)
    df.to_csv(filename, index=False)
    print("save to csv:", filename, "...success...")


def exists(file):
    return os.path.exists(file)


def create_dir(path):
    if exists(path) is not True:
        print("create file path:", path)
        os.mkdir(path)


def get_or_create_path(p: Union[str, Path], return_str: bool = True):
    path = Path(p).expanduser().resolve()
    if path.suffix:
        path.parent.mkdir(parents=True, exist_ok=True)
    else:
        path.mkdir(parents=True, exist_ok=True)
    return str(path) if return_str else path


def get_time_str():
    return datetime.now().strftime("%m-%d_%H-%M")




