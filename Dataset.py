#!/usr/bin/python
# -*- coding: utf-8 -*-

# ======================= DATASET ====================================
#
# 0) Cat
# 1) Tree
# 3) Dog
# 2) Horse
#
# ====================================================================
import glob
import os.path
import sys
import numpy as np
import tensorflow as tf
import logging as log
import pickle
import gzip
from timeit import default_timer as timer


IMG_SIZE = 224

LABELS_DICT = {
    'Cat': 0,
    'Tree': 1,
    'Horse': 2,
    'Dog': 3,
}


"""
Count total number of images
"""
def getNumImages(image_dir):
    count = 0
    for dirName, subdirList, fileList in os.walk(image_dir):
        for img in fileList:
            count += 1
    return count

"""
Return the dataset as images and labels
"""
def convertDataset(image_dir):

    num_labels = len(LABELS_DICT)
    label = np.eye(num_labels)  # Convert labels to one-hot-vector

    log.info("Start processing images (Dataset.py) ")
    start = timer()
    for dirName in sorted(os.listdir(image_dir)):
        path = os.path.join(image_dir, dirName)
        if not os.path.isdir(path):
            continue
        # Label by class name, not directory order, so train and test sets agree
        if dirName not in LABELS_DICT:
            log.warning("Skipping unknown class directory '%s'" % dirName)
            continue
        label_i = label[LABELS_DICT[dirName]]
        print("ONE_HOT_ROW = ", label_i)
        for img in os.listdir(path):
            img_path = os.path.join(path, img)
            if os.path.isfile(img_path) and (img.endswith('jpeg') or
                                             (img.endswith('jpg'))):
                # TF 2.x: Use tf.io.read_file and eager execution
                img_bytes = tf.io.read_file(img_path)
                img_u8 = tf.image.decode_jpeg(img_bytes, channels=3)
                # TF 2.x: Convert to float32 directly
                image = tf.image.convert_image_dtype(img_u8, tf.float32)
                # TF 2.x: Use tf.image.resize_with_crop_or_pad
                img_padded_or_cropped = tf.image.resize_with_crop_or_pad(image, IMG_SIZE, IMG_SIZE)
                img_padded_or_cropped = tf.reshape(img_padded_or_cropped, shape=[IMG_SIZE * IMG_SIZE, 3])
                # TF 2.x: No need for .eval() in eager execution
                yield img_padded_or_cropped.numpy(), label_i
    end = timer()
    log.info("End processing images (Dataset.py) - Time = %.2f sec" % (end-start))


def saveDataset(image_dir, file_path):
    with gzip.open(file_path, 'wb') as file:
        for img, label in convertDataset(image_dir):
            pickle.dump((img, label), file)
            

def loadDataset(file_path):
    with gzip.open(file_path) as file:
        while True:
            try:
                yield pickle.load(file)
            except EOFError:
                break

def saveShuffle(l, file_path='images_shuffled.pkl'):
    with gzip.open(file_path, 'wb') as file:
        for img, label in l:
            pickle.dump((img, label), file)
