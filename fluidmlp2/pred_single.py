import shutil
import sys

sys.path.append('..')
import os
import json

import tensorflow as tf
from dataset import DataSet
from model1 import Model
from utils.hash import hash_file
from pred_log import write_log

config_json = r'./config.json'

if __name__ == '__main__':
    gpus = tf.config.list_physical_devices(device_type='GPU')
    # tf.config.set_visible_devices(devices=gpus[1:2], device_type='GPU')
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(device=gpu, enable=True)

    cfg = json.load(open(config_json))

    # load the dataset
    dataset = DataSet(cfg['datasets_folder'], dt=cfg['dt'])

    if not os.path.exists(cfg['model_folder']):
        raise Exception('no model folder found')

    model = Model(cfg['mlp_units'], cfg['mlp_back_units'], trainable=False)
    checkpoint = tf.train.Checkpoint(model=model)
    if tf.train.latest_checkpoint(cfg['model_folder']) is not None:
        latest_checkpoint = tf.train.latest_checkpoint(cfg['model_folder'])
        checkpoint.restore(latest_checkpoint)

    select_list = []
    os.makedirs(cfg['pred_single_folder'], exist_ok=True)
    if len(select_list):
        for select in select_list:
            raise Exception('no code for non-none select_list')
    else:
        while True:
            select_file, label_file = dataset.get_random_pair_files()
            hash_id = hash_file(select_file)
            print(hash_id, select_file, end='...')
            pred_path = os.path.join(cfg['pred_single_folder'], hash_id + '.csv')
            if cfg['is_log']:
                write_log(hash_id, select_file)

            data = dataset.build_pair_data_from_files(select_file, label_file)  # [-1, 10]

            feature, label = data[:, :7], data[:, 7:10]

            pred, fluid_mask = model.pred(inputs=feature)  # [-1, 3]
            data = dataset.build_pred_single_result(feature, label, pred, fluid_mask)

            dataset.save_pred_csv(data, pred_path)
