#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os
import scipy.io as sio 
import numpy as np
import torch
import matplotlib.pyplot as plt
import math
from numpy.lib.stride_tricks import as_strided as ast
#from skimage.measure import structural_similarity as ssim
from sklearn.metrics import mean_absolute_error as mae
from skimage.metrics import mean_squared_error as mse
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
from PIL import Image

def prediction_syn_results(input_1,input_2,pred_out,real_out):

    input_1_res = torch.reshape(input_1,(1,256,256))
    input_2_res = torch.reshape(input_2,(1,256,256))
    real_res = torch.reshape(real_out,(1,256,256))
    pred_res = torch.reshape(pred_out,(1,256,256))
        
    input_1_images = input_1_res.cpu().detach().numpy()
    input_2_images = input_2_res.cpu().detach().numpy()
    real_images = real_res.detach().numpy() 
    pred_images = pred_res.cpu().detach().numpy()

    return input_1_images, input_2_images, pred_images,real_images

class LambdaLR():
    def __init__(self, n_epochs, offset, decay_start_epoch):
        assert ((n_epochs - decay_start_epoch) > 0), "Decay must start before the training session ends!"
        self.n_epochs = n_epochs
        self.offset = offset
        self.decay_start_epoch = decay_start_epoch

    def step(self, epoch):
        return 1.0 - max(0, epoch + self.offset - self.decay_start_epoch)/(self.n_epochs - self.decay_start_epoch)
    

class Logger(object):
	'''Save training process to log file with simple plot function.'''
	def __init__(self, fpath, title=None, resume=False): 
		self.file = None
		self.resume = resume
		self.title = '' if title == None else title
		if fpath is not None:
			if resume: 
				self.file = open(fpath, 'r') 
				name = self.file.readline()
				self.names = name.rstrip().split('\t')
				self.numbers = {}
				for _, name in enumerate(self.names):
					self.numbers[name] = []

				for numbers in self.file:
					numbers = numbers.rstrip().split('\t')
					for i in range(0, len(numbers)):
						self.numbers[self.names[i]].append(numbers[i])
				self.file.close()
				self.file = open(fpath, 'a')  
			else:
				self.file = open(fpath, 'w')

	def set_names(self, names):
		if self.resume: 
			pass
		# initialize numbers as empty list
		self.numbers = {}
		self.names = names
		for _, name in enumerate(self.names):
			self.file.write(name)
			self.file.write('\t')
			self.numbers[name] = []
		self.file.write('\n')
		self.file.flush()


	def append(self, numbers):
		assert len(self.names) == len(numbers), 'Numbers do not match names'
		for index, num in enumerate(numbers):
			self.file.write("{0:.6f}".format(num))
			self.file.write('\t')
			self.numbers[self.names[index]].append(num)
		self.file.write('\n')
		self.file.flush()

	def plot(self, names=None):   
		names = self.names if names == None else names
		numbers = self.numbers
		for _, name in enumerate(names):
			x = np.arange(len(numbers[name]))
			plt.plot(x, np.asarray(numbers[name]))
		plt.legend([self.title + '(' + name + ')' for name in names])
		plt.grid(True)

	def close(self):
		if self.file is not None:
			self.file.close()
             

class AverageMeter(object):
	"""Computes and stores the average and current value
	   Imported from https://github.com/pytorch/examples/blob/master/imagenet/main.py#L247-L262
	"""
	def __init__(self):
		self.reset()

	def reset(self):
		self.val = 0
		self.sum = 0
		self.count = 0

	def update(self, val, n=1):
		self.val = val
		self.sum += val * n
		self.count += n
		
	def avg(self):
		return self.sum / self.count

def mkdir_p(path):
	'''make dir if not exist'''
	try:
		os.makedirs(path)
	except OSError as exc:  # Python > 2.5
		if exc.errno == errno.EEXIST and os.path.isdir(path):
			pass
		else:
			raise    
            

        
def model_task(inputs,task_id):
    if task_id == 1:
        in_id1 = 0
        in_id2 = 1
        out_id = 2
    #print(np.array(inputs[0]).shape)
    x1 = torch.reshape(inputs[in_id1],[1,1,256,256]).type(torch.FloatTensor)
    x2 = torch.reshape(inputs[in_id2],[1,1,256,256]).type(torch.FloatTensor)
    x3 = torch.reshape(inputs[out_id],[1,1,256,256]).type(torch.FloatTensor)
    
    return x1,x2,x3

def weights_init_normal(m):
    classname = m.__class__.__name__
    if classname.find("Conv") != -1:
        torch.nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find("BatchNorm2d") != -1:
        torch.nn.init.normal_(m.weight.data, 1.0, 0.02)
        torch.nn.init.constant_(m.bias.data, 0.0)
        
        
def ErrorMetrics(vol_s, vol_t, data_range):

    assert len(vol_s.shape) == len(vol_t.shape) == 3
    assert vol_s.shape[0] == vol_t.shape[0]
    assert vol_s.shape[1] == vol_t.shape[1]
    assert vol_s.shape[2] == vol_t.shape[2]

    errors = {}
    
    vol_s = vol_s.astype(np.float32)

    errors['MAE'] = mae(np.squeeze(vol_s), np.squeeze(vol_t))
    errors['MSE'] = mse(vol_s, vol_t)
    errors['SSIM'] = ssim(np.squeeze(vol_s), np.squeeze(vol_t), data_range=data_range*2)
    errors['PSNR'] = psnr(vol_t, vol_s, data_range=data_range*2)

    return errors
