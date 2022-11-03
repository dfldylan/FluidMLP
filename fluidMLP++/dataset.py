import os
import random
import numpy as np

from taichi_file_utils.files import find_files, get_fps_from_filename, get_data_from_file, RotateClass, save_csv,save_pred_csv


class DataSet(object):
    def __init__(self, dataset_folder, is_target_vel=False, dt=None, is_random_rotate=False):
        self.dataset_folder = dataset_folder
        self.files = find_files(dataset_folder)
        self.is_target_vel = is_target_vel
        self.dt = dt
        self.is_random_rotate = is_random_rotate

    def get_random_pair_files(self):
        while True:
            select_file = random.choice(self.files)
            # print(select_file)
            fps = get_fps_from_filename(select_file)
            label_file = os.path.join(os.path.dirname(select_file), str(fps + 1) + '.csv')
            if os.path.exists(label_file):
                break
        return select_file, label_file

    def build_pair_data_from_files(self, select_file, label_file, random_rotate=False):
        return self.build_pair_data(get_data_from_file(select_file), get_data_from_file(label_file),
                                    target_vel=self.is_target_vel, dt=self.dt,
                                    random_rotate=random_rotate)

    def get_random_pair_data(self, random_rotate=False):
        select_file, label_file = self.get_random_pair_files()
        data = self.build_pair_data_from_files(select_file, label_file, random_rotate)
        return data

    def get_train_data(self):
        return self.get_random_pair_data(random_rotate=self.is_random_rotate)

    # def get_single_pred_data(self):
    #     return self.get_random_pair_data(random_rotate=False)

    def get_random_file(self, num=1):
        if num != 1:
            raise Exception('no code for num != 1')
        return random.choice(self.files)

    def build_predicted(self, select_file):
        self.fps = get_fps_from_filename(select_file)
        self.current_data = self._build_predicted(get_data_from_file(select_file))
        return self.current_data, self.fps

    def _build_predicted(self, table_data):
        pos, vel, phase = table_data[:, :3], table_data[:, 3:6], table_data[:, 6:7]
        data = np.concatenate([pos, vel, phase], axis=1)
        return data  # [-1, 7]


    def build_pair_data(self, table_data, label_data, dt=None, target_vel=False, random_rotate=False):
        pos, vel, phase = table_data[:, :3], table_data[:, 3:6], table_data[:, 6:7]
        l_pos, l_vel, l_phase = label_data[:, :3], label_data[:, 3:6], label_data[:, 6:7]

        if not np.all(np.equal(phase, l_phase)):
            print("change between two fps!")
            return None

        out = l_vel
        # accel instead of vel
        if not target_vel:
            out -= vel
            out /= dt

        if random_rotate:
            rotate = RotateClass()
            pos[:, 0], pos[:, 2] = rotate(pos[:, 0], pos[:, 2])
            vel[:, 0], vel[:, 2] = rotate(vel[:, 0], vel[:, 2])
            out[:, 0], out[:, 2] = rotate(out[:, 0], out[:, 2])

        data = np.concatenate([pos, vel, phase, out], axis=1)
        return data  # [-1, 10]

    def build_next(self, table_data, pred, fluid_mask, dt=None, target_vel=False):
        '''

        :param inputs: [N, 7]
        :param pred:  [F, 3]
        :param fluid_mask:  [N]
        :return: [-1, 7]
        '''
        pos, vel, phase = table_data[:, :3], table_data[:, 3:6], table_data[:, 6:7]

        if not target_vel:
            pred *= dt
            vel[fluid_mask] += pred

        pos += vel * dt

        return np.concatenate((pos, vel, phase), axis=1)
        # return pd.DataFrame(data=, columns=['pos0', 'pos1', 'pos2', 'vel0', 'vel1', 'vel2', 'mass'])

    def save_csv(self, data, path):
        save_csv(data, path)

    def build_pred_single_result(self, feature, label, pred, fluid_mask):
        table_data = np.concatenate((feature, label, label), axis=1)  # [-1, 13]
        table_data[fluid_mask, 10:13] = pred
        return table_data

    def save_pred_csv(self, data, path):
        save_pred_csv(data, path)


if __name__ == '__main__':
    dataset = DataSet()
    data = dataset.get_train_data()
    # print(data)
