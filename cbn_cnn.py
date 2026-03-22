# %%
import torch
import numpy as np
from torch import nn
from d2l import torch as d2l
from joblib.externals.loky.backend.context import get_context
import os
import h5py
import multiprocessing
import sys
import psutil
import copy
import time
import torch.utils.data as Data
import pandas as pd
import pywt
import scipy.fft as fft
import matplotlib.pyplot as plt
import itertools
import torch.nn.functional as F
from torch.nn import init
from tqdm import tqdm
from scipy import signal

os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

BASE_EFFECT_TOP_CURRENT = 100
EFFECT_AREA_NO_ZERO_CURRENT = 1

def checkcurrent(cur_current,CurrentZero,CurrentAmplify,BASE_EFFECT_TOP_CURRENT,EffectCurrentAmplify,EFFECT_AREA_NO_ZERO_CURRENT):

    tmp_result = 0
    checkflag = 0

    cur_current = np.array(cur_current)
    abs_arr = np.abs(cur_current)

    max_current = np.max(abs_arr)

    tmp_result = np.sum(np.array(cur_current) ** 2)

    if (max_current * CurrentAmplify > BASE_EFFECT_TOP_CURRENT):
        tmp_result = tmp_result * EffectCurrentAmplify * EffectCurrentAmplify * 100
        if (tmp_result > EFFECT_AREA_NO_ZERO_CURRENT):
            checkflag = 1
    return  checkflag

def normalize(data):
    dmean, dstd = np.mean(data, axis=0, keepdims=True), np.std(data, axis=0, keepdims=True)
    data = (data - dmean) / (dstd)
    data[np.isnan(data)] = 0
    return dmean, dstd, data


def fix_normalize(data, dmean, dstd):
    data = (data - dmean) / (dstd)
    data[np.isnan(data)] = 0
    return data
feature_num = 9
class ConditionalBatchNorm2d(nn.BatchNorm2d):

    """Conditional Batch Normalization"""

    def __init__(self, num_features, eps=1e-05, momentum=0.1,
                 affine=False, track_running_stats=True):
        super(ConditionalBatchNorm2d, self).__init__(
            num_features, eps, momentum, affine, track_running_stats
        )

    def forward(self, input, weight, bias, **kwargs):
        self._check_input_dim(input)

        exponential_average_factor = 0.0

        if self.training and self.track_running_stats:
            self.num_batches_tracked += 1
            if self.momentum is None:  # use cumulative moving average
                exponential_average_factor = 1.0 / self.num_batches_tracked.item()
            else:  # use exponential moving average
                exponential_average_factor = self.momentum

        output = F.batch_norm(input, self.running_mean, self.running_var,
                              self.weight, self.bias,
                              self.training or not self.track_running_stats,
                              exponential_average_factor, self.eps)
        if weight.dim() == 1:
            weight = weight.unsqueeze(0)
        if bias.dim() == 1:
            bias = bias.unsqueeze(0)
        size = output.size()
        weight = weight.unsqueeze(-1).unsqueeze(-1).expand(size)
        #print(weight.shape)
        #print(output.shape)
        bias = bias.unsqueeze(-1).unsqueeze(-1).expand(size)
        return weight * output + bias



class LinearConditionalBatchNorm2d(ConditionalBatchNorm2d):

    def __init__(self, num_classes, num_features, eps=1e-5, momentum=0.1,
                 affine=False, track_running_stats=True):
        super(LinearConditionalBatchNorm2d, self).__init__(
            num_features, eps, momentum, affine, track_running_stats
        )
        self.weights = nn.Sequential(nn.BatchNorm1d(feature_num),
                                nn.Linear(num_classes, num_features))
        self.biases = nn.Sequential(nn.BatchNorm1d(feature_num),
                                nn.Linear(num_classes, num_features))

        self._initialize()

    def _initialize(self):
        init.ones_(self.weights[-1].weight.data)
        init.zeros_(self.biases[-1].weight.data)

    def forward(self, input, c, **kwargs):
        weight = self.weights(c)
        bias = self.biases(c)

        return super(LinearConditionalBatchNorm2d, self).forward(
                     input, weight, bias)
    
class MyCnn(nn.Module):
    def __init__(self):
        super(MyCnn, self).__init__()

        self.conv1_l = nn.Sequential(
            nn.Conv2d(
                in_channels=1,
                out_channels=4,
                kernel_size=7,
                stride=1,
                padding=1,
            ),
            LinearConditionalBatchNorm2d(feature_num,4),
            nn.ReLU(),
            nn.MaxPool2d(
                kernel_size=3,
                stride=3
            ),
        )

        self.conv2_l = nn.Sequential(
            nn.Conv2d(
                in_channels=4,
                out_channels=8,
                kernel_size=3,
                stride=1,
                padding=0,

            ),
            LinearConditionalBatchNorm2d(feature_num,8),
            nn.ReLU(),
            nn.MaxPool2d(
                kernel_size=2,
                stride=2
            ),
            nn.Flatten()
        )

        self.classifier = nn.Sequential(
            nn.Linear(9*8+feature_num, 64),
            nn.ReLU(),
            nn.Linear(64, 16),
            nn.ReLU(),
            nn.Linear(16, 2)
        )

    def forward(self, x, x_nomal):
        x1 = x
        for name, layer in self.conv1_l.named_children():
            if name == '1':
                x1 = layer(x1, x_nomal)
            else:
                x1 = layer(x1)
        x2 = x1
        for name, layer in self.conv2_l.named_children():
            if name == '1':
                x2 = layer(x2, x_nomal)
            else:
                x2 = layer(x2)
        x3 = torch.cat([x2, x_nomal], dim=1)
        output = self.classifier(x3)
        return output
    

def readsample(path_dir_have, path_dir_no, coff, long_cycle_num,checkcount):

    train_sample = []
    test_sample = []
    train_label = []
    test_label = []

    no_file_name = []
    have_file_name = []
    have_sample = []
    no_sample = []


    half_cycle_current = []
    long_cycle_current = []
    half_count = 0
    train_filename = []
    test_filename = []

    files = os.listdir(path_dir_no)
    for file in files:
        print(file)

        if (file.endswith(".TXT")): 
            file_path = os.path.join(path_dir_no, file)
            fin = open(file_path, 'r')
            lines = fin.readlines()

            for i, ob in enumerate(lines):
                if (ob.startswith("CurrentZero\t")):
                    ob = ob.strip('\n')
                    ob = ob.replace(" ", "")
                    ob = ob.split("\t")
                    CurrentZero = int(ob[1])

                elif (ob.startswith("CurrentAmplify\t")):
                    ob = ob.strip('\n')
                    ob = ob.replace(" ", "")
                    ob = ob.split("\t")
                    CurrentAmplify = float(ob[1])
                elif (ob.startswith("EffectCurrentAmplify\t")):
                    ob = ob.strip('\n')
                    ob = ob.replace(" ", "")
                    ob = ob.split("\t")
                    EffectCurrentAmplify = float(ob[1])

                elif (ob.startswith("C\t")):
                    ob = ob.strip('\n')
                    ob = ob.replace(" ", "")
                    ob = ob.split("\t")
                    tmp_num = (int(ob[1])-CurrentZero)
                    half_cycle_current.append(tmp_num)
                    half_count = half_count + 1
                    if (half_count == 64):
                        half_count = 0

                        long_cycle_current.append(half_cycle_current.copy())
                        half_cycle_current.clear()

                else:
                    pass
            lines.clear()
            fin.close()
            half_cycle_current.clear()

            long_cycle_count = len(long_cycle_current)
            test_sample_count = 0
            total_sample_count = 0
            if (long_cycle_count > 0):

                i = 0
                j = 0
                checkflag_count = 0
                while (i <= long_cycle_count - long_cycle_num):
                    checkflag_count = 0
                    checkflag = checkcurrent(long_cycle_current[i], CurrentZero, CurrentAmplify,
                                             BASE_EFFECT_TOP_CURRENT,
                                             EffectCurrentAmplify, EFFECT_AREA_NO_ZERO_CURRENT)
                    if (checkflag == 1): 
                        for j in range(long_cycle_num): 
                            checkflag = checkcurrent(long_cycle_current[i + j], CurrentZero, CurrentAmplify,
                                                     BASE_EFFECT_TOP_CURRENT,
                                                     EffectCurrentAmplify, EFFECT_AREA_NO_ZERO_CURRENT)
                            if (checkflag == 1): 
                                checkflag_count = checkflag_count + 1
                            if(checkflag_count>=checkcount):
                                break
                        if(checkflag_count>=checkcount):

                            for j in range(long_cycle_num):

                                half_cycle_current.append(long_cycle_current[i+j])

                            total_sample_count = total_sample_count + 1
                            file_index = file_path + '_pos_' + str(i)

                            if ((int(1 / (1 - coff)) * (test_sample_count) == total_sample_count - 1)):
                                test_sample.append(half_cycle_current.copy())
                                test_label.append(0)
                                test_filename.append(file_index)
                                # no_sample.append(half_cycle_current.copy())
                                # no_file_name.append(file_index)
                                half_cycle_current.clear()
                                test_sample_count += 1
                            else:
                                train_sample.append(half_cycle_current.copy())
                                train_label.append(0)
                                train_filename.append(file_index)
                                # no_sample.append(half_cycle_current.copy())
                                # no_file_name.append(file_index)
                                half_cycle_current.clear()


                    i = i + 1
                long_cycle_current.clear()
                half_cycle_current.clear()

            long_cycle_current.clear()
            half_cycle_current.clear()
    no_arc = len(train_sample) + len(test_sample)
    print('no_arc:', no_arc)


    current_big10A = 0
    current_samll10A = 0
    half_cycle_current = []
    long_cycle_current = []
    files = os.listdir(path_dir_have)
    arc_label = []
    cur_pos = 0
    arc_pos = []
    arc_num = 0
    max_current = 0

    for file in files:
        print(file)

        if (file.endswith(".TXT")):  
            file_path = os.path.join(path_dir_have, file)  
            fin = open(file_path, 'r')
            lines = fin.readlines()
            for i, ob in enumerate(lines):
                if (ob.startswith("******")):
                    ob = ob.strip('\n')
                    ob = ob.replace("*", "")
                    ob = ob.replace(" ", "")
                    cur_pos = int(ob)
                elif (ob.startswith("CurrentZero\t")):
                    ob = ob.strip('\n')
                    ob = ob.replace(" ", "")
                    ob = ob.split("\t")
                    CurrentZero = int(ob[1])

                elif (ob.startswith("CurrentAmplify\t")):
                    ob = ob.strip('\n')
                    ob = ob.replace(" ", "")
                    ob = ob.split("\t")
                    CurrentAmplify = float(ob[1])
                elif (ob.startswith("EffectCurrentAmplify\t")):
                    ob = ob.strip('\n')
                    ob = ob.replace(" ", "")
                    ob = ob.split("\t")
                    EffectCurrentAmplify = float(ob[1])

                elif (ob.startswith("E\t")):
                    ob = ob.strip('\n')
                    ob = ob.replace(" ", "")
                    ob = ob.split("\t")
                    arc_label.append(int(ob[1]))
                    if (int(ob[1]) == 1):
                        arc_pos.append(cur_pos - 1)

                elif (ob.startswith("C\t")):
                    ob = ob.strip('\n')
                    ob = ob.replace(" ", "")
                    ob = ob.split("\t")
                    tmp_num = (int(ob[1])-CurrentZero)
                    half_cycle_current.append(tmp_num)

                    half_count = half_count + 1
                    if (half_count == 64):
                        half_count = 0

                        long_cycle_current.append(half_cycle_current.copy())
                        half_cycle_current.clear()
            lines.clear()
            fin.close()
            if (len(arc_pos) >= checkcount):
                long_cycle_count = len(arc_label)
                half_cycle_current = []
                total_sample_count = 0
                test_sample_count = 0
                # head_flag = 0
                # tail_flag = 0
                # mid_flag = 0

                i = 0
                j = 0
                while (i <= long_cycle_count - long_cycle_num):
                    checkflag_count = 0
                    arc_num = 0
                    for j in range(long_cycle_num):
                        arc_num = arc_num + arc_label[i + j]
                    if (arc_num >= checkcount):


                        checkflag = checkcurrent(long_cycle_current[i], CurrentZero, CurrentAmplify,
                                                 BASE_EFFECT_TOP_CURRENT,
                                                 EffectCurrentAmplify, EFFECT_AREA_NO_ZERO_CURRENT)
                        if (checkflag == 1):
                            for j in range(long_cycle_num): 
                                checkflag = checkcurrent(long_cycle_current[i + j], CurrentZero, CurrentAmplify,
                                                         BASE_EFFECT_TOP_CURRENT,
                                                         EffectCurrentAmplify, EFFECT_AREA_NO_ZERO_CURRENT)
                                if (checkflag == 1):
                                    checkflag_count = checkflag_count + 1
                                if (checkflag_count >= checkcount):
                                    break
                            if (checkflag_count >= checkcount):
                                for j in range(long_cycle_num):
                                    half_cycle_current.append(long_cycle_current[j + i])

                                file_index = file_path + '_pos_' + str(i)
                                total_sample_count = total_sample_count + 1

                                if ((int(1 / (1 - coff)) * (test_sample_count) == total_sample_count - 1)):
                                    test_sample.append(half_cycle_current.copy())
                                    test_label.append(1)
                                    test_filename.append(file_index)
                                    # have_sample.append(half_cycle_current.copy())
                                    # have_file_name.append(file_index)
                                    half_cycle_current.clear()
                                    test_sample_count += 1
                                else:
                                    train_sample.append(half_cycle_current.copy())
                                    train_label.append(1)
                                    train_filename.append(file_index)
                                    # have_sample.append(half_cycle_current.copy())
                                    # have_file_name.append(file_index)
                                    half_cycle_current.clear()

                    i = i + 1

                half_cycle_current = []
                long_cycle_current = []
                arc_label = []
                arc_pos = []
                cur_pos = 0
            else:
                half_cycle_current = []
                long_cycle_current = []
                arc_label = []
                arc_pos = []
                cur_pos = 0


    print('train_sample:', len(train_sample),
          '  test_sample:', len(test_sample)
          )

    return train_sample, train_label, test_sample, test_label,train_filename,test_filename

# %%
def evaluate_accuracy_gpu(net, data_iter, device=None):
    if isinstance(net, nn.Module):
        net.eval()
        if not device:
            device = next(iter(net.parameters())).device
    metric = d2l.Accumulator(2)
    loss_all = d2l.Accumulator(2)
    loss = loss_fn.to(device)
    with torch.no_grad():
        for X, x_nomal, y in data_iter:
            if isinstance(X, list):
                X = [x.to(device) for x in X]
                x_nomal = x_nomal.float().to(device)
            else:
                X = X.float().to(device)
                x_nomal = x_nomal.float().to(device)
            y = y.to(device)
            y_hat = net(X, x_nomal)
            #loss = FocalLoss(alpha=0.25,gamma=2)
            test_l = loss(y_hat, y)
            metric.add(d2l.accuracy(y_hat, y), y.numel())
            loss_all.add(test_l*y.numel(),y.numel())
    return metric[0] / metric[1], loss_all[0]/loss_all[1]

# %%
#@save
def train(net, train_iter, test_iter, start_epoch,num_epochs, lr, device):
    if not continuetrain:
        print('init weight')
        def init_weights(m):
            if type(m) == nn.Linear or type(m) == nn.Conv2d:
                nn.init.xavier_uniform_(m.weight)
        net.apply(init_weights)

    print('training on', device)
    net.to(device)

    lr_start = pow(0.9,start_epoch//20)*lr

    optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weightdecay)
    StepLR = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.9, last_epoch=-1)
    # StepLR = torch.optim.lr_scheduler.CosineAnnealingLR(
    #                 optimizer, 
    #                 T_max = 20, 
    #                 eta_min=1e-8)
    # #loss = FocalLoss(alpha=0.25,gamma=2)
    loss = loss_fn.to(device)

    # animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs],
    #                         legend=['train loss', 'train acc', 'test acc'])
    
    #timer, num_batches = d2l.Timer(), len(train_iter)
    timer= d2l.Timer()

    min_testloss = 1e5
    max_testacc = 0
    table = np.arange(3*num_epochs, dtype= float).reshape(3, num_epochs)
    save_path = '.\\model\\resnetvit_halfsec\\'
            
    if not os.path.exists(save_path):
        print('make dir:',save_path)
        os.makedirs(save_path)
    for epoch in range(start_epoch,num_epochs):
        metric = d2l.Accumulator(3)
        net.train()
        for i, (X, x_nomal, y) in enumerate(train_iter):
            if i%100 == 0:
                print(epoch,i)
            #print(X.shape, x_nomal.shape)
            timer.start()
            optimizer.zero_grad()
            X, x_nomal, y = X.float().to(device), x_nomal.float().to(device), y.to(device)
            y_hat = net(X, x_nomal)
            l = loss(y_hat, y)
            #if i==0:print('i=0',l)
            l.backward()
            optimizer.step()
            with torch.no_grad():
                metric.add(l * X.shape[0], d2l.accuracy(y_hat, y), X.shape[0])
            timer.stop()
            #train_l = metric[0] / metric[2]
            train_l = metric[0]
            train_acc = metric[1] / metric[2]
            #if i==0:print('i=0',train_l)
            # if (i + 1) % (num_batches // 5) == 0 or i == num_batches - 1:
            #     animator.add(epoch + (i + 1) / num_batches,
            #                 (train_l, train_acc, None))                   
        test_acc, test_l = evaluate_accuracy_gpu(net, test_iter)
        StepLR.step()

        table[0][epoch] = train_acc
        table[1][epoch] = test_acc
        table[2][epoch] = train_l

        if test_acc > max_testacc:
            min_testloss = test_l
            max_testacc = test_acc
            torch.save(net.state_dict(),save_path+'start'+str(start_epoch)+'_model_maxvalid.pt') 

        if (epoch+1)%5 == 0:
            save_name = save_path+'model_epoch'+str(epoch+1)+'.pt'
            torch.save(net.state_dict(), save_name)
        print(f'\nRepeat number : {renum+1}, epoch : {epoch}, Train loss : {train_l}, Train acc ：{train_acc}, '
                f'Test loss : {test_l}, Test acc : {test_acc}\n') 
        file_path = save_path+'trainprocess_'+str(start_epoch)+'.xlsx'
        df_data_save = pd.DataFrame(table[:, 0:epoch+1])
        df_data_save.index = ['train_acc','test_acc','train_l']
        df_data_save.to_excel(file_path, 'SelectData', index=False)
        # animator.add(epoch + 1, (None, None, test_acc))
    save_name = save_path+'model_epoch_latest.pt'
    torch.save(net.state_dict(), save_name)
    print(f'loss {train_l:.3f}, train acc {train_acc:.3f}, '
          f'test acc {test_acc:.3f}')
    print(f'{metric[2] * num_epochs / timer.sum():.1f} examples/sec '
          f'on {str(device)}')
    print(f'max test acc = {max_testacc} ,min test loss = {min_testloss}')

    data_df = pd.DataFrame(table)
    data_df.index = ['train_acc','test_acc','train_l']
    writer = pd.ExcelWriter(save_path+'trainpro_lenetdwt_vit.xlsx')
    data_df.to_excel(writer,float_format='%.5f')
    writer.save()

    return train_acc, test_acc

def list_directories(path):
    return [d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))]



def calculate_energy(data):
    return np.sum(np.abs(data) ** 2)


def wavelet_decomposition_and_energy(signal, wavelet='db4', level=3):

    coeffs = pywt.wavedec(signal, wavelet, level=level)  # 小波分解
    energies = []  


    for i, coeff in enumerate(coeffs):
        energy = round(calculate_energy(coeff),4)
        energies.append(energy)
        # print(f"Level {i} energy: {energy}")

    return energies

def power_spectral_entropy(signal, fs, nfft=1024, noverlap=None, nperseg=None, plot=False):

    if nperseg is None and noverlap is None:
        X = fft.rfft(signal, n=nfft)
        Pxx = np.abs(X) ** 2 / nfft 
        freqs = np.fft.rfftfreq(n=nfft, d=1 / fs) 
    else:
        f, t, Sxx = signal.spectrogram(signal, fs, nperseg=nperseg, noverlap=noverlap, nfft=nfft, mode='magnitude',
                                       detrend=False, return_onesided=True)
        Pxx = np.mean(Sxx, axis=1) 
        freqs = f

    max = 0
    index = 0
    for i in range(len(Pxx)):
        if(max<Pxx[i]):
            max = Pxx[i]
            index = i

    if(index == 0):
        Pxx[index] = Pxx[index + 1]
    elif(index == (len(Pxx)-1)):
        Pxx[index] = Pxx[index - 1]
    else:
        if(Pxx[index+1]>Pxx[index-1]):
            Pxx[index] = Pxx[index - 1]
        else:
            Pxx[index] = Pxx[index + 1]

    Pxx_normalized = Pxx / np.sum(Pxx)

    if np.any(Pxx_normalized == 0):
        Pxx_normalized[Pxx_normalized == 0] = np.finfo(float).eps
    PSE = -np.sum(Pxx_normalized * np.log2(Pxx_normalized))
    if plot:
        plt.plot(freqs, Pxx_normalized, label='Power Spectrum')
        plt.xlabel('Frequency (Hz)')
        plt.ylabel('Normalized Power')
        plt.title('Power Spectrum and Spectral Entropy (PSE = {:.4f})'.format(PSE))
        plt.legend()
        plt.grid(True)
        plt.show()
    return PSE


def _maxdist_fast(x_i, x_j):
    """计算两个序列集合之间的最大距离，向量化版本"""
    return np.max(np.abs(x_i[:, np.newaxis, :] - x_j[np.newaxis, :, :]), axis=2)


def _phi_fast(m, r, N, x):
    """计算φ(m, r, N)的向量化版本"""
    x_m = np.lib.stride_tricks.sliding_window_view(x, window_shape=m)
    i = np.arange(N - m + 1)
    j = np.arange(m, N - m + 1) 

    x_i = x_m[i]
    x_j = x_m[j]

    A = _maxdist_fast(x_i, x_j)

    x_mplus1 = np.lib.stride_tricks.sliding_window_view(x, window_shape=m + 1)
    i_plus1 = np.arange(N - m)  
    j_plus1 = np.arange(m + 1, N - m) 
    x_i_plus1 = x_mplus1[i_plus1]
    x_j_plus1 = x_mplus1[j_plus1]
    B = _maxdist_fast(x_i_plus1, x_j_plus1[:-1]) 

    num = np.sum(A <= r)
    den = np.sum(B <= r)

    if den == 0:
        return 0, 0

    return num / (N - m), den / (N - m - 1)


def sample_entropy(x, m, r, data_length=None):
    if data_length is None:
        N = len(x)
    else:
        N = data_length
    Cm, Cmplus1 = _phi_fast(m, r, N, x)
    return -np.log(Cmplus1 / Cm) if Cmplus1 > 0 else -float('inf')

time_cal = [0,0,0,0]
def cal_result(sample):
    fs = 6400
    flattern_sample = []
    time1 = time.time()
    low_current_ave = round(np.mean(sample),4)
    low_current_std = round(np.std(sample),4)
    max_value = np.max(np.array(sample))
    min_value = np.min(np.array(sample))
    # square_sum = round(np.sum(np.array(sample) ** 2),4)

    flattern_sample = np.array(sample).flatten()



    if(max_value>abs(min_value)):
        max_abs_value = max_value
    else:
        max_abs_value = abs(min_value)
    time2 = time.time()
    time_cal[0] += time2 - time1

    time3 = time.time()
    normal_signal = flattern_sample/max_abs_value
    PSE_have = round(power_spectral_entropy(normal_signal, fs), 4)
    time4 = time.time()
    time_cal[1] += time4 - time3

    time5 = time.time()
    energies = wavelet_decomposition_and_energy(normal_signal, wavelet='db4', level=3)
    total_energy = np.sum(energies)
    time6 = time.time()
    time_cal[2] += time6 - time5

    time7 = time.time()
    energy_ratios = np.array(energies) / total_energy
    entropy_have = round(-np.sum(energy_ratios * np.log2(energy_ratios)),4)
    time8 = time.time()
    time_cal[3] += time8 - time7

    return PSE_have,entropy_have,energies,low_current_ave,low_current_std,max_value,min_value,max_abs_value


if __name__ == "__main__":

    start_time = time.time()
    cpu_num = os.cpu_count()
    if len(sys.argv) > 1:

        for i in range(len(sys.argv)):
            print('传入的参数为:', sys.argv[i])

        else:
            print('传入的参数为:', sys.argv[1])
            ModelPath = sys.argv[1:]
    else:
        print('未传入参数')
        ModelPath = r'F:\电科院'

    ModelPath = str(ModelPath)
    ModelPath = ModelPath.replace("[", "")
    ModelPath = ModelPath.replace("]", "")
    ModelPath = ModelPath.replace("'", "")

    inputname = []
    feature_selection_test = []
    tmpsample = []
    config_train_epochs = []
    config_total_model_num = []
    config_learn_rate = []
    config_batch = []
    config_loseweight = []
    config_check_cal_corr = []
    config_wupan_coff = []
    config_loupan_coff = []
    config_CPU_num = []
    config_dropout = []
    config_CurrentZero = []
    config_CurrentAmplify = []
    full_trainmodel_config_path = str(ModelPath) + '\\' + 'trainmodel_config.txt'
    f = open(full_trainmodel_config_path, 'r')
    config_lines = f.readlines()
    low_current = []
    high_current = []
    high_h_current = []
    high_v_current = []
    tmp_result = []
    final_trainsample = []

    final_testsample = []


    Traindirname = []
    Developdirname = []
    for i, ob in enumerate(config_lines):
        if ob.startswith("train_epochs"):
            ob = ob.strip('\n')
            ob = ob.replace(" ", "")
            #                ob = ob.replace("\t", "")
            ob = ob.split("\t")
            config_train_epochs.append(int(ob[1]))
        elif ob.startswith("train_model_num"):
            ob = ob.strip('\n')
            ob = ob.replace(" ", "")
            #                ob = ob.replace("\t", "")
            ob = ob.split("\t")
            config_total_model_num.append(int(ob[1]))
        elif ob.startswith("learning_rate"):
            ob = ob.strip('\n')
            ob = ob.replace(" ", "")
            #                ob = ob.replace("\t", "")
            ob = ob.split("\t")
            config_learn_rate.append(float(ob[1]))
        elif ob.startswith("train_batchsize"):
            ob = ob.strip('\n')
            ob = ob.replace(" ", "")
            #                ob = ob.replace("\t", "")
            ob = ob.split("\t")
            config_batch.append(int(ob[1]))
        elif ob.startswith("*"):
            print('reading info:')

        elif ob.startswith("wupan_coff"):
            ob = ob.strip('\n')
            ob = ob.replace(" ", "")
            #                ob = ob.replace("\t", "")
            ob = ob.split("\t")
            config_wupan_coff.append(float(ob[1]))

        elif ob.startswith("loupan_coff	"):
            ob = ob.strip('\n')
            ob = ob.replace(" ", "")
            #                ob = ob.replace("\t", "")
            ob = ob.split("\t")
            config_loupan_coff.append(float(ob[1]))
        elif ob.startswith("train_CPU_num"):
            ob = ob.strip('\n')
            ob = ob.replace(" ", "")
            #                ob = ob.replace("\t", "")
            ob = ob.split("\t")
            config_CPU_num.append(int(ob[1]))
        elif ob.startswith("loseweight"):
            ob = ob.strip('\n')
            ob = ob.replace(" ", "")
            #                ob = ob.replace("\t", "")
            ob = ob.split("\t")
            config_loseweight.append(float(ob[1]))
        elif ob.startswith("CurrentZero"):
            ob = ob.strip('\n')
            ob = ob.replace(" ", "")
            #                ob = ob.replace("\t", "")
            ob = ob.split("\t")
            config_CurrentZero.append(float(ob[1]))
        elif ob.startswith("CurrentAmplify"):
            ob = ob.strip('\n')
            ob = ob.replace(" ", "")
            #                ob = ob.replace("\t", "")
            ob = ob.split("\t")
            config_CurrentAmplify.append(float(ob[1]))
        else:
            ob = ob.strip('\n')
            ob = ob.replace(" ", "")

            ob = ob.split("\t")
            Traindirname.append(ob[0])
            Developdirname.append(ob[0])

    f.close()

    total_channel_num = len(Developdirname)

    channel_num = 0
    for channel_num in range(total_channel_num):
        epochs = config_train_epochs[channel_num]

        total_model_num = config_total_model_num[channel_num]

        inputname = []
        feature_selection_test = []
        corr_importance = []
        feature_index = 0
        loseweight = config_loseweight[channel_num]
        wupan_coff = config_wupan_coff[channel_num]
        loupan_coff = config_loupan_coff[channel_num]
        CurrentZero = config_CurrentZero[channel_num]

        CurrentAmplify = config_CurrentAmplify[channel_num]

        learn_rate = config_learn_rate[channel_num]  # 0.01
        batch = config_batch[channel_num]

        Train_have = str(ModelPath) + '\\' + 'TrainSample' + '\\' + Traindirname[
            channel_num] + '\\' + 'ConvertedData' + '\\' + 'have'
        Train_no = str(ModelPath) + '\\' + 'TrainSample' + '\\' + Traindirname[
            channel_num] + '\\' + 'ConvertedData' + '\\' + 'no'
        TrainSample, TrainLabel, TestSample, TestLabel,train_filename,test_filename = readsample(Train_have, Train_no, 0.75, 16, 8)

        TrainSample = np.array(TrainSample)
        TestSample = np.array(TestSample)

        TrainLabel = np.array(TrainLabel)
        TestLabel = np.array(TestLabel)

        trainsample_add = []
        testsample_add = []
        some_iterable = list(range(len(TrainSample)))
        for k in tqdm(some_iterable):
            tmp_have_sample = TrainSample[k]

            PSE, entropy, energies, low_current_ave, low_current_std, max_value, min_value,max_abs_value = cal_result(
                tmp_have_sample)
            #tmp_result = [PSE, entropy, energies[0], energies[1], energies[2], energies[3], low_current_ave,
            #              low_current_std, max_value, min_value]
            tmp_result = [entropy, energies[0], energies[1], energies[2], energies[3], low_current_ave,
                          low_current_std, max_value, min_value]
            trainsample_add.append(tmp_result)
            tmp_result = []
            normalized_Sample = tmp_have_sample/max_abs_value
            final_trainsample.append(normalized_Sample.copy())

        some_iterable = list(range(len(TestSample)))
        for k in tqdm(some_iterable):
            tmp_have_sample = TestSample[k]
            PSE, entropy, energies, low_current_ave, low_current_std, max_value, min_value,max_abs_value = cal_result(tmp_have_sample)
            #tmp_result = [PSE, entropy, energies[0], energies[1], energies[2], energies[3], low_current_ave,low_current_std, max_value, min_value]
            tmp_result = [entropy, energies[0], energies[1], energies[2], energies[3], low_current_ave,low_current_std, max_value, min_value]
            testsample_add.append(tmp_result)
            tmp_result = []
            normalized_Sample = tmp_have_sample / max_abs_value
            final_testsample.append(normalized_Sample.copy())
        
        trainsample_add = np.array(trainsample_add)
        dmean, dstd, normal_trainsample_add = normalize(trainsample_add)
        dmean = np.array(dmean)
        dstd = np.array(dstd)
        testsample_add = np.array(testsample_add)
        normal_testsample_add = fix_normalize(testsample_add,dmean,dstd)

        del TrainSample
        del TestSample
        train_t = torch.from_numpy(np.array(final_trainsample)).type(torch.float32)
        test_t = torch.from_numpy(np.array(final_testsample)).type(torch.float32)


        train_t = torch.unsqueeze(train_t,dim=1)
        test_t = torch.unsqueeze(test_t,dim=1)
        train_normal_tensor = torch.from_numpy(np.array(normal_trainsample_add)).type(torch.float32)
        test_normal_tensor = torch.from_numpy(np.array(normal_testsample_add)).type(torch.float32)


        y_train_t = torch.from_numpy(TrainLabel).type(torch.int64)
        y_test_t = torch.from_numpy(TestLabel).type(torch.int64)
        print(train_t.shape, test_t.shape, train_normal_tensor.shape)
        train_ds = Data.TensorDataset(train_t, train_normal_tensor, y_train_t)  # Dataset
        test_ds = Data.TensorDataset(test_t, test_normal_tensor, y_test_t)

        best_model_result = []
        p_cpu_affinity = psutil.Process()

    print(torch.cuda.is_available())
    print(torch.__version__)
    print(torch.version.cuda)

    # %%
    weightdecay = 1 * 1e-4  # 1e-4
    stepsize = 20
    gammarate = 0.9

    model = MyCnn()
    

    X = torch.ones((2,1,16,64),dtype=torch.float)
    X_nomal = torch.ones((2,feature_num),dtype=torch.float)
    X=model(X, X_nomal)
    # total = sum([param.nelement() for param in model.parameters()])
    # print("Number of parameter: %.2fM" % (total/1e6))
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor([loseweight, 1.0]))
    start_epoch = 0
    continuetrain = 0
    save_path =  '.\\model\\resnetvit_halfsec\\'
    print("train num length: ",len(train_ds),"valid num length: ",len(test_ds))
    if continuetrain == 1:
        model.load_state_dict(torch.load(save_path+'model_epoch'+str(start_epoch)+'.pt'),strict=True)
        print("successful load net")

    train_acc_lst = []
    test_acc_lst = []
    time_lst = []
    timer = d2l.Timer()
    train_dl = Data.DataLoader(train_ds, batch_size=batch, shuffle=True)  # DataLoader
    train_dl_noshuffle = Data.DataLoader(train_ds, batch_size=batch, shuffle=False)  # DataLoader
    test_dl = Data.DataLoader(test_ds, batch_size=batch)
    print(time_cal)
    # timer.start()
    # test_acc, test_l = evaluate_accuracy_gpu(model, train_dl,device='cpu')
    # test_acc, test_l = evaluate_accuracy_gpu(model, test_dl,device='cpu')
    # dura = timer.stop()
    # print(dura)
    for renum in range(1):
        timer.start()
        train_acc, test_acc = train(model, train_dl, test_dl, start_epoch ,epochs, learn_rate, d2l.try_gpu())
        dura = timer.stop()
        train_acc_lst.append(train_acc)
        test_acc_lst.append(test_acc)
        time_lst.append(dura)

    print('train_acc :\n',train_acc_lst)
    print('test_acc :\n',test_acc_lst)
    print('time_lst :\n',time_lst)
    #plt.show()





