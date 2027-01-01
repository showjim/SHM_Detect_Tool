# -*- coding: utf-8 -*-
import sys
import copy
import math
import torch
from torch import nn

import pandas as pd
import numpy as np
import torch.utils.data as data
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


def load_custom_shm_data(
    batch_size: int,
    root: str = 'custom_SHM_data.csv',
    val_ratio: float = 0.18,
    seed: int = 42,
    deduplicate: bool = True,
):
    """Load the custom shmoo CSV dataset with a deterministic stratified split."""
    if sys.platform.startswith('win'):
        num_workers = 0  # 0
    else:
        num_workers = 0

    dataset = CsvDataset(root, deduplicate=deduplicate)

    # Group indices by full multi-label combination.
    label_groups: dict = {}
    for idx in range(len(dataset)):
        label_key = tuple(dataset.Y_train[idx].tolist())
        label_groups.setdefault(label_key, []).append(idx)

    rng = np.random.default_rng(seed)
    train_indices = []
    val_indices = []
    for idxs in label_groups.values():
        if len(idxs) >= 2:
            shuffled = list(idxs)
            rng.shuffle(shuffled)
            n_val = max(1, round(len(shuffled) * val_ratio))
            n_val = min(n_val, len(shuffled) - 1)
            val_indices.extend(shuffled[:n_val])
            train_indices.extend(shuffled[n_val:])
        else:
            # Extremely rare label combinations stay in the training set.
            train_indices.extend(idxs)

    if not val_indices and len(dataset) >= 2:
        val_indices.append(train_indices.pop())
    train_indices.sort()
    val_indices.sort()

    train_dataset = data.Subset(dataset, train_indices)
    val_dataset = data.Subset(dataset, val_indices)

    effective_bs = max(1, min(batch_size, len(train_dataset)))
    drop_last = (
        len(train_dataset) > effective_bs
        and len(train_dataset) % effective_bs == 1
    )
    train_iter = torch.utils.data.DataLoader(
        train_dataset, batch_size=effective_bs, shuffle=True,
        num_workers=num_workers, drop_last=drop_last)
    test_iter = torch.utils.data.DataLoader(
        val_dataset, batch_size=effective_bs, shuffle=False,
        num_workers=num_workers)

    return train_iter, test_iter


class FlattenLayer(nn.Module):
    def __init__(self):
        super(FlattenLayer, self).__init__()

    def forward(self, x):  # x shape: (batch, *, *, ...)
        return x.view(x.shape[0], -1)


def evaluate_accuracy(data_iter, net):
    net.eval()
    # net.train()
    try:
        net_device = next(net.parameters()).device
    except StopIteration:
        net_device = device
    acc_sum, n, acc_sum_pf = 0.0, 0, 0.0
    with torch.no_grad():
        for X, y in data_iter:
            X, y = X.to(net_device), y.to(net_device)
            y_hat = net(X)
            y_hat = reformat_output(y_hat)
            check_result = torch.sum(y_hat == y, 1)
            check_result_pf = torch.logical_and(y_hat[:, 0] == y[:, 0], y_hat[:, 1] == y[:, 1])
            acc_sum += (check_result == 6).float().sum().item()
            acc_sum_pf += check_result_pf.float().sum().item()
            n += y.shape[0]
    net.train()
    if n == 0:
        return 0.0, 0.0
    return acc_sum / n, acc_sum_pf / n


def sgd(params, lr, batch_size):  # d2lzh_pytorch
    for param in params:
        param.data -= lr * param.grad / batch_size


def train_network(net, train_iter, test_iter, loss, num_epochs, batch_size,
                  params=None, lr=None, optimizer=None, plot=False,
                  scheduler=None, restore_best=True, logger=print,
                  epoch_callback=None):
    try:
        net_device = next(net.parameters()).device
    except StopIteration:
        net_device = device
    if plot:
        import matplotlib.pyplot as plt
        plt.ion()
        fig = plt.figure()
        plt.axis([0, 100, 0., 1.])
        plt.grid()
    best_score = (-1.0, -1.0)
    best_state = None
    for epoch in range(num_epochs):
        # adjust_learning_rate(optimizer, epoch, lr)
        train_l_sum, train_acc_sum, n = 0.0, 0.0, 0
        for X, y in train_iter:
            X, y = X.to(net_device), y.to(net_device)
            y_hat = net(X)
            l = loss(y_hat, y)  # .sum()
            # Reset the grad
            if optimizer is not None:
                optimizer.zero_grad()
            elif params is not None and params[0].grad is not None:
                for param in params:
                    param.grad.data.zero_()
            l.backward()
            if optimizer is None:
                sgd(params, lr, batch_size)
            else:
                optimizer.step()  # Set the parameters
            train_l_sum += l.item()
            # train_acc_sum += (y_hat.argmax(dim=1) == y).sum().item()

            y_hat = reformat_output(y_hat)

            check_result = torch.sum(y_hat == y, 1)
            train_acc_sum += (check_result == 6).sum().item()
            n += y.shape[0]
        test_acc, test_acc_pf = evaluate_accuracy(test_iter, net)
        if optimizer is not None:
            optimizer.zero_grad()
        if plot:
            plt.plot(epoch, test_acc, '.r')
            plt.plot(epoch, test_acc_pf, '+b')
            plt.pause(0.001)
        score = (test_acc, test_acc_pf)
        improved = score > best_score
        if improved:
            best_score = score
            best_state = copy.deepcopy(
                {k: v.detach().cpu() for k, v in net.state_dict().items()})
        loss_avg = train_l_sum / n if n > 0 else 0.0
        acc_avg = train_acc_sum / n if n > 0 else 0.0
        logger('epoch %d, loss %.4f, train acc %.3f, test acc %.3f, test acc P/F %.3f' % (
            epoch + 1, loss_avg, acc_avg, test_acc, test_acc_pf))
        if epoch_callback is not None:
            epoch_callback({
                "arch": "v1",
                "epoch": int(epoch + 1),
                "epochs": int(num_epochs),
                "loss": float(loss_avg),
                "train_exact": float(acc_avg),
                "val_exact": float(test_acc),
                "val_pf": float(test_acc_pf),
                "is_best": bool(improved),
            })
        if scheduler is not None:
            scheduler.step()
    if restore_best and best_state is not None:
        net.load_state_dict(best_state)
    if plot:
        plt.grid()
        plt.ioff()
        plt.grid()


def decode_predictions(
    logits: torch.Tensor, threshold: float = 0.5
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert raw model logits (N, 6) to (binary_preds, probabilities).

    Does NOT mutate input tensor. Enforces mutually exclusive Fail/Pass via
    argmax on columns [0, 1], and independent sigmoid thresholding on [2..5].
    """
    probs = torch.sigmoid(logits)
    preds = (probs >= threshold).to(dtype=logits.dtype)
    pf_idx = torch.argmax(logits[:, 0:2], dim=1)
    preds[:, 0] = (pf_idx == 0).to(dtype=logits.dtype)
    preds[:, 1] = (pf_idx == 1).to(dtype=logits.dtype)
    return preds, probs


def reformat_output(y_hat: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    """Backward-compatible wrapper returning binary multi-label predictions."""
    preds, _ = decode_predictions(y_hat, threshold=threshold)
    return preds


def get_custom_shm_labels(labels, type):
    text_labels = ['Fail', 'Pass', 'Vol', 'Freq', 'Marginal', 'Hole']
    result_list = []
    for i in range(len(labels)):
        result = type + ': '
        for j in range(len(labels[i])):
            if labels[i][j] == 1.:
                result = result + '-' + text_labels[j]
        result_list.append(result)
    return result_list
    # return [text_labels[int(i)] for i in labels]


def show_shm_fig(images, labels):
    # use_svg_display()
    import matplotlib.pyplot as plt
    _, figs = plt.subplots(5, int(len(images) / 5), figsize=(12, 8))
    plt.tight_layout()
    figs = figs.flatten()
    for f, img, lbl in zip(figs, images, labels):
        f.imshow(img.view((img.shape[1], img.shape[2])).numpy(), cmap='RdYlGn')
        f.set_title(lbl)
        f.axes.get_xaxis().set_visible(False)
        f.axes.get_yaxis().set_visible(False)
    plt.show()


class CsvDataset(data.Dataset):

    def __init__(self, csv_file, deduplicate: bool = True):
        """
        Args:
            csv_file (string): Path to the csv file with annotations.
            root_dir (string): Directory with all the images.
            transform (callable, optional): Optional transform to be applied
                on a sample.
            deduplicate (bool): Skip duplicated shmoo matrices.
        """
        self.data_count = 0
        self.duplicate_count = 0
        x_list = []
        y_list = []
        seen_grids: set[bytes] = set()
        self.result_dict = {'Fail': 0, 'Pass': 1, 'Vol': 2, 'Freq': 3, 'Marginal': 4, 'Hole': 5}
        # self.result_dict = {'Fail':                   [1, 0, 0, 0, 0, 0],
        #                     'Pass':                   [0, 1, 0, 0, 0, 0],
        #                     'Fail-Vol':               [1, 0, 1, 0, 0, 0],
        #                     'Fail-Freq':              [1, 0, 0, 1, 0, 0],
        #                     'Fail-Marginal':          [1, 0, 0, 0, 1, 0],
        #                     'Fail-Hole':              [1, 0, 0, 0, 0, 1],
        #                     'Pass-Marginal':          [0, 1, 0, 0, 1, 0],
        #                     'Fail-Vol-Freq':          [1, 0, 1, 1, 0, 0],
        #                     'Fail-Vol-Hole':          [1, 0, 1, 0, 0, 1],
        #                     'Fail-Vol-Marginal':      [1, 0, 1, 0, 1, 0],
        #                     'Fail-Freq-Marginal':     [1, 0, 0, 1, 1, 0],
        #                     'Fail-Freq-Hole':         [1, 0, 0, 1, 0, 1],
        #                     'Fail-Marginal-Hole':     [1, 0, 0, 0, 1, 1]}
        self.csv_df = pd.read_csv(csv_file, iterator=True, header=None)
        # Read data in chunck
        go = True
        while go:
            try:
                cur_result = self.csv_df.get_chunk(1).values[0][0]
                tmp_y = self.convert_result(cur_result)
                tmp_x = self.csv_df.get_chunk(11).values
                tmp_x = self.convert_SHM_data(tmp_x)
                tmp_x = tmp_x[None, :, :]
            except StopIteration:
                go = False
                break
            except Exception as e:
                print(f"Error reading training data at sample {self.data_count}: {e}")
                go = False
                break
            if deduplicate:
                grid_key = tmp_x.tobytes()
                if grid_key in seen_grids:
                    self.duplicate_count += 1
                    continue
                seen_grids.add(grid_key)
            y_list.append(tmp_y)
            x_list.append(tmp_x)
            self.data_count += 1
        print('The Training Data Set Count is: ', self.data_count)
        # Reshape the data
        y = np.array(y_list)
        x = np.vstack(x_list)
        x = x.reshape(-1, 1, 11, 11)

        self.X_train = torch.tensor(x, dtype=torch.float)
        self.Y_train = torch.tensor(y, dtype=torch.float)

    def __len__(self):
        # print len(self.landmarks_frame)
        # return len(self.landmarks_frame)
        return len(self.Y_train)

    def __getitem__(self, idx):
        return self.X_train[idx], self.Y_train[idx]

    def convert_SHM_data(self, tmp_np):
        tmp_np[tmp_np == 'P'] = 1.
        tmp_np[tmp_np == 'p'] = 1.
        tmp_np[tmp_np == '.'] = 0.
        tmp_np[tmp_np == '*'] = 1.
        tmp_np[tmp_np == '#'] = 0.
        tmp_np = tmp_np.astype(float)
        return tmp_np

    def convert_result(self, text:str):
        result = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        text_list = text.split('-')
        dict_keys = self.result_dict.keys()
        for i in range(len(text_list)):
            if text_list[i] in dict_keys:
                result[self.result_dict[text_list[i]]] = 1.0
            else:
                print('Wrong Key Word Found in Training Data')
        return result


class CsvDataset_Test(data.Dataset):

    def __init__(self, csv_file, mode='training'):
        """
        Args:
            csv_file (string): Path to the csv file with annotations.
            root_dir (string): Directory with all the images.
            transform (callable, optional): Optional transform to be applied
                on a sample.
        """
        self.data_count = 0
        x = np.zeros([1, 11, 11], dtype=float)
        # y = [['Dummy']] #np.zeros([1], dtype=str)
        y = []
        self.raw_dict = {}
        self.result_dict = {'Fail': 0, 'Pass': 1, 'Vol': 2, 'Freq': 3, 'Marginal': 4, 'Hole': 5}

        self.csv_df = pd.read_csv(csv_file, iterator=True, header=None)
        # Read data in chunck
        go = True
        while go:
            try:
                tmp_y = [self.csv_df.get_chunk(1).values[0][0]]
                tmp_x = self.csv_df.get_chunk(11).values
            except StopIteration:
                go = False
                break
            except Exception as e:
                print(f"Error reading test data at sample {self.data_count}: {e}")
                go = False
                break
            self.raw_dict[tmp_y[0]] = tmp_x.tolist()
            tmp_x = self.convert_SHM_data(tmp_x)
            tmp_x = tmp_x[None, :, :]

            y.append(tmp_y)
            if self.data_count == 0:
                x = tmp_x
            else:
                x = np.vstack((x, tmp_x))
            self.data_count += 1
        print('The Test Data Set Count is: ', self.data_count)
        # Reshape the data
        # y = y.reshape(y.shape[0], y.shape[1])
        # x = x.reshape(-1, 1, 11, 11)
        x = x.reshape(-1, 1, np.size(x, 1), np.size(x, 2))

        self.X_train = torch.tensor(x, dtype=torch.float)
        self.Y_train = y  # np.array(y) #torch.tensor(y)
        pass

    def __len__(self):
        # print len(self.landmarks_frame)
        # return len(self.landmarks_frame)
        return len(self.Y_train)

    def __getitem__(self, idx):
        return self.X_train[idx], self.Y_train[idx]

    def convert_SHM_data(self, tmp_np):
        tmp_np[tmp_np == 'P'] = 1.
        tmp_np[tmp_np == 'p'] = 1.
        tmp_np[tmp_np == '.'] = 0.
        tmp_np[tmp_np == '*'] = 1.
        tmp_np[tmp_np == '#'] = 0.
        tmp_np = tmp_np.astype(float)
        return tmp_np


class CsvDataset_Test_Serial(data.Dataset):

    def __init__(self, shmoo_body, shmoo_title):
        """
        Args:
            csv_file (string): Path to the csv file with annotations.
            root_dir (string): Directory with all the images.
            transform (callable, optional): Optional transform to be applied
                on a sample.
        """
        # self.data_count = 0
        # x = np.zeros([1, 11, 11], dtype=float)
        # y = [['Dummy']] #np.zeros([1], dtype=str)
        # y = []
        self.raw_dict = {}
        self.result_dict = {'Fail': 0, 'Pass': 1, 'Vol': 2, 'Freq': 3, 'Marginal': 4, 'Hole': 5}

        # self.csv_df = pd.read_csv(csv_file, iterator=True, header=None)
        # # Read data in chunck
        # go = True
        # while go:
        #     try:
        #         tmp_y = [self.csv_df.get_chunk(1).values[0][0]]
        #         tmp_x = self.csv_df.get_chunk(11).values
        #         self.raw_dict[tmp_y[0]] = tmp_x.tolist()
        #         tmp_x = self.convert_SHM_data(tmp_x)
        #         tmp_x = tmp_x[None, :, :]
        #
        #         y.append(tmp_y)
        #         if self.data_count == 0:
        #             x = tmp_x
        #         else:
        #             x = np.vstack((x, tmp_x))
        #         self.data_count += 1
        #     except Exception as e:
        #         print(type(e))
        #         go = False
        # print('The Training Data Set Count is: ', self.data_count)
        # Reshape the data
        # y = y.reshape(y.shape[0], y.shape[1])
        # x = x.reshape(-1, 1, 11, 11)
        self.raw_dict[shmoo_title] = shmoo_body

        tmp_x = np.asarray(shmoo_body)
        x = self.convert_SHM_data(tmp_x)
        x = x.reshape(-1, np.size(x, 0), np.size(x, 1))
        x = x.reshape(-1, 1, np.size(x, 1), np.size(x, 2))
        y = [shmoo_title]
        self.X_train = torch.tensor(x, dtype=torch.float)
        self.Y_train = y  # np.array(y) #torch.tensor(y)
        pass

    def __len__(self):
        # print len(self.landmarks_frame)
        # return len(self.landmarks_frame)
        return len(self.Y_train)

    def __getitem__(self, idx):
        return self.X_train[idx], self.Y_train[idx]

    def convert_SHM_data(self, tmp_np):
        tmp_np[tmp_np == 'P'] = 1.
        tmp_np[tmp_np == 'p'] = 1.
        tmp_np[tmp_np == '.'] = 0.
        tmp_np[tmp_np == '*'] = 1.
        tmp_np[tmp_np == '#'] = 0.
        tmp_np = tmp_np.astype(float)
        return tmp_np


def corr2d(X, K):  #
    h, w = K.shape
    Y = torch.zeros((X.shape[0] - h + 1, X.shape[1] - w + 1))
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            Y[i, j] = (X[i: i + h, j: j + w] * K).sum()
    return Y


def pool2d(X, pool_size, mode='max'):
    X = X.float()
    p_h, p_w = pool_size
    Y = torch.zeros(X.shape[0] - p_h + 1, X.shape[1] - p_w + 1)
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            if mode == 'max':
                Y[i, j] = X[i: i + p_h, j: j + p_w].max()
            elif mode == 'avg':
                Y[i, j] = X[i: i + p_h, j: j + p_w].mean()
    return Y


class Conv2D(nn.Module):
    def __init__(self, kernel_size):
        super(Conv2D, self).__init__()
        self.weight = nn.Parameter(torch.randn(kernel_size))
        self.bias = nn.Parameter(torch.randn(1))

    def forward(self, x):
        return corr2d(x, self.weight) + self.bias


class AlexNet(nn.Module):
    def __init__(self):
        super().__init__()

        # This is pre-norm layer, may do not need it
        # self.input_norm = nn.Sequential(nn.BatchNorm2d(1))

        # First ConV layer, 2x2 kernel, input is 1 channel, output 32 channels, setp 1, padding = 1
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )

        # Pooling layer 3x3, step 2, no padding, but not used in this case
        # self.max_pool1 = nn.MaxPool2d(3, 2)

        # Second ConV layer, 3x3 kernel, input is 32 channels, output 16 channels, setp 1, padding = 1
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU()
        )

        # Third ConV layer, 3x3 kernel, input is 16 channels, output 8 channels, setp 1, padding = 1
        self.conv3 = nn.Sequential(
            nn.Conv2d(16, 8, 3, padding=1),
            nn.BatchNorm2d(8),
            nn.ReLU()
        )
        # Fourth ConV layer, 3x3 kernel, input is 8 channels, output 4 channels, setp 1, no padding
        self.conv4 = nn.Sequential(
            nn.Conv2d(8, 4, 3, padding=0),
            nn.BatchNorm2d(4),
            nn.ReLU()
        )

        # Pooling layer 3x3, step 2, no padding, but not used in this case
        # self.max_pool2 = nn.MaxPool2d(3, 2)

        # Fifth FC layer, input is 10x10x4, output is 64
        self.fc1 = nn.Sequential(
            nn.Linear(84, 42),
            nn.BatchNorm1d(42),
            nn.ReLU(),
            # nn.Dropout(0.2)
        )

        # Sixth FC layer, input is 64, output is 32
        self.fc2 = nn.Sequential(
            nn.Linear(42, 21),
            nn.BatchNorm1d(21),
            nn.ReLU(),
            # nn.Dropout(0.5)
        )

        # Seventh FC layer, input is 32, output is 6
        self.fc3 = nn.Sequential(
            nn.Linear(21, 6),
            # nn.BatchNorm1d(6),
            # nn.Sigmoid()
        )

    def forward(self, x):
        output_num = [4, 2, 1]
        # x = self.input_norm(x)
        x = self.conv1(x)
        # x = self.max_pool1(x)
        x = self.conv2(x)
        # x = self.max_pool2(x)
        x = self.conv3(x)
        x = self.conv4(x)

        x = self.spatial_pyramid_pool(x, x.size(0), [int(x.size(2)), int(x.size(3))], output_num)

        # 将图片矩阵拉平
        # x = x.view(x.shape[0], -1)

        x = self.fc1(x)
        x = self.fc2(x)
        x = self.fc3(x)
        return x

    def spatial_pyramid_pool(self, previous_conv, num_sample, previous_conv_size, out_pool_size):
        '''
        previous_conv: a tensor vector of previous convolution layer
        num_sample: an int number of image in the batch
        previous_conv_size: an int vector [height, width] of the matrix features size of previous convolution layer
        out_pool_size: a int vector of expected output size of max pooling layer

        returns: a tensor vector with shape [1 x n] is the concentration of multi-level pooling
        '''
        # print(previous_conv.size())
        for i in range(len(out_pool_size)):
            x = F.adaptive_max_pool2d(
                previous_conv, (out_pool_size[i], out_pool_size[i]))
            if i == 0:
                spp = x.view(num_sample, -1)
                # spp = x.view(x.shape[0], -1)
                # print("spp size:",spp.size())
            else:
                # print("size:",spp.size())
                spp = torch.cat((spp, x.view(num_sample, -1)), 1)
                # spp = torch.cat((spp, x.view(x.shape[0], -1)), 1)
        return spp
