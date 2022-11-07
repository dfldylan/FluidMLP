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

global_step = -1
config_json = r'./config.json'

if __name__ == '__main__':
    gpus = tf.config.list_physical_devices(device_type='GPU')
    # tf.config.set_visible_devices(devices=gpus[1:2], device_type='GPU')
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(device=gpu, enable=True)

    cfg = json.load(open(config_json))

    # load the dataset
    dataset = DataSet(cfg['datasets_folder'], dt=cfg['dt'])

    # # initial and import(optional) the model
    # os.makedirs(cfg['model_folder'], exist_ok=True)
    # os.makedirs(cfg['tensorboard_folder'], exist_ok=True)

    if not os.path.exists(cfg['model_folder']):
        raise Exception('no model folder found')

    model = Model(cfg['mlp_units'], cfg['mlp_back_units'], trainable=False)
    # optimizer = tf.optimizers.Adam(learning_rate=cfg['learning_rate'])
    checkpoint = tf.train.Checkpoint(model=model)
    # manager = tf.train.CheckpointManager(checkpoint, directory=cfg['model_folder'], max_to_keep=10,
    #                                      keep_checkpoint_every_n_hours=1)
    if tf.train.latest_checkpoint(cfg['model_folder']) is not None:
        latest_checkpoint = tf.train.latest_checkpoint(cfg['model_folder'])
        checkpoint.restore(latest_checkpoint)
        # global_step = int(os.path.split(latest_checkpoint)[1].split(r'-')[1])
    # summary_writer = tf.summary.create_file_writer(cfg['tensorboard_folder'])

    select_list = []

    if len(select_list):
        for select in select_list:
            pass
    else:
        while True:
            select_file = dataset.get_random_file()
            hash_id = hash_file(select_file)
            print(hash_id, select_file)
            pred_folder = os.path.join(cfg['pred_folder'], hash_id)
            os.makedirs(pred_folder, exist_ok=cfg['allow_folder_rewrite'])
            shutil.copy(select_file, pred_folder)
            if cfg['is_log']:
                write_log(hash_id, select_file)

            data, fps = dataset.build_predicted(select_file)  # [-1, 7]
            for i in range(cfg['pred_fps']):
                fps += 1
                print(fps, end='...')
                pred, fluid_mask = model.pred(inputs=data)  # [-1, 3]
                next_data = dataset.build_next(data, pred, fluid_mask, dt=cfg['dt'])

                print('ok!')
                data = next_data
                new_path = os.path.join(pred_folder, str(fps) + '.csv')
                dataset.save_csv(data, new_path)
