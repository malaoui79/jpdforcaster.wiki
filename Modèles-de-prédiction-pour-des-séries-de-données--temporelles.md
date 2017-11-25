import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
%matplotlib inline
import matplotlib.pyplot as plt
import time
from math import sqrt
from sklearn.metrics import mean_squared_error


accident = pd.read_csv("XXXXXXX")

#Fonction permettant de contruire la time series dans un format facilement exploitable
def build_indexed_ts(frame, date_label, value_label):
    ts = pd.DataFrame()
    
    frame.reset_index(inplace=True)
    
    ts['ds'] = pd.to_datetime(frame[date_label])
    ts['y'] = pd.to_numeric(frame[value_label])
   
    ts.set_index('ds', inplace=True)
    ts.sort_index(inplace=True)
    
    return ts



#Prepare for machine learning
def prepareWithoutLabel(serie, dim):
    sequence_length = dim
    size = len(serie)
    result = []
    for i in range(size-sequence_length):
        result.append(serie[i:i+sequence_length])
        
    result = np.array(result) 
    
    number_of_sequence = result.shape[0]
    train_set_size = round(0.8 * number_of_sequence)
    
    train_set = result[:int(train_set_size), :]
    
    x_train = train_set[:, :]
    x_test = result[int(train_set_size):, :]
    
    return [x_train, x_test]