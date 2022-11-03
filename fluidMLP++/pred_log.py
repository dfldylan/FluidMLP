import os

import pandas as pd

log_path = r'./pred_log.csv'


def write_log(id, path):
    if not os.path.exists(log_path):
        df = pd.DataFrame(columns=['id', 'path'])
    else:
        df = pd.read_csv(log_path)

    df.loc[len(df)] = {'id': id, 'path': path}
    # df.append({'id': id, 'path': path}, ignore_index=True)
    df.drop_duplicates().to_csv(log_path, index=False)
