#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#coding:utf8
import os
from torch.utils import data
import numpy as np
from torchvision import  transforms as T
from funcs.utils import *
import torch
import scipy.io as scio
import pandas as pd
import cv2
import glob
import matplotlib.pyplot as plt


def loadSubjectData(path):
    
    data = np.load(path).astype(np.float32)
    #data = torch.from_numpy(data.astype(np.float32))
    
    return data


class MultiModalityData_load(data.Dataset):
    
    def __init__(self,opt,transforms=None,train=True,test=False):
        
        self.opt   = opt
        self.test  = test
        self.train = train
        
        if self.test:
            T1c_paths  = glob.glob(opt.test_T1c_path)
            T1d_paths  = glob.glob(opt.test_T1d_path)
            T2d_paths  = glob.glob(opt.test_T2d_path)
            
        if self.train:
            T1c_paths  = glob.glob(opt.train_T1c_path)
            T1d_paths  = glob.glob(opt.train_T1d_path)
            T2d_paths  = glob.glob(opt.train_T2d_path)

        T1c_data_paths      = sorted(T1c_paths)
        T1d_data_paths      = sorted(T1d_paths)
        T2d_data_paths      = sorted(T2d_paths)
        self.T1c_data_paths = np.array(T1c_data_paths)
        self.T1d_data_paths = np.array(T1d_data_paths)
        self.T2d_data_paths = np.array(T2d_data_paths)
                
        
    def __getitem__(self,index):
        
        # path
        T1c_cur_path  = self.T1c_data_paths[index]
        T1d_cur_path  = self.T1d_data_paths[index]
        T2d_cur_path  = self.T2d_data_paths[index]
        
        # get images
        data_T1c = loadSubjectData(T1c_cur_path)
        data_T1d = loadSubjectData(T1d_cur_path)
        data_T2d = loadSubjectData(T2d_cur_path)
        ### NEED TO BE CONFIRMED ###
        mean_T1c = np.float32(T1c_cur_path.rsplit('_',2)[1])
        mean_T1d = np.float32(T1d_cur_path.rsplit('_',2)[1])
        mean_T2d = np.float32(T2d_cur_path.rsplit('_',2)[1])
        std_T1c = np.float32(T1c_cur_path.rsplit('_',1)[1].rsplit('.',1)[0])
        std_T1d = np.float32(T1d_cur_path.rsplit('_',1)[1].rsplit('.',1)[0])
        std_T2d = np.float32(T2d_cur_path.rsplit('_',1)[1].rsplit('.',1)[0])

        data_T1c = (data_T1c-mean_T1c) / std_T1c
        data_T1d = (data_T1d-mean_T1d) / std_T1d
        data_T2d = (data_T2d-mean_T2d) / std_T2d

        data_T1c = data_T1c.reshape([1,256,256])
        data_T1d = data_T1d.reshape([1,256,256])
        data_T2d = data_T2d.reshape([1,256,256])
        

        return data_T1d, data_T2d, data_T1c, T1d_cur_path, T2d_cur_path, T1c_cur_path
    
    
    
    def __len__(self):
        return len(self.T1c_data_paths)
    
     
