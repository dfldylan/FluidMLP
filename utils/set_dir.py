import os
import shutil


def set_dir(folder, no_empty_ok=False):
    if os.path.exists(folder):
        if len(os.listdir(folder)) == 0:
            return
        else:
            if not no_empty_ok:
                print('folder no empty!')
            else:
                shutil.rmtree(folder)
    os.makedirs(folder)
