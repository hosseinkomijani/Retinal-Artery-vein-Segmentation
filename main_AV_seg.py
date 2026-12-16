
import os
from PIL import Image
import numpy as np
from matplotlib import pyplot as plt
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping

# custom importing:
from metrics_for_multiclasses import *




print('\n''\n''\n')
print(tf.config.list_physical_devices('GPU'))
print('\n''\n''\n')



IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS= 896,896,3  # target size 
num_outputs= 4

#----------------------------
##### model importing


from model_UNnet_with_dropout_layer_without_batch_normalization_AV import standard_unet_model
model= standard_unet_model(num_outputs, IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS)  



# Datasets path               
train_img_dir= (r'/users/hkomijani/Datasets/00 final to train/msrcr2 resized 896/train')  
train_mask_dir=(r'/users/hkomijani/Datasets/00 final to train/AV mask to 0,1,2,3 resized 896/train')  

val_img_dir=(r'/users/hkomijani/Datasets/00 final to train/msrcr2 resized 896/val')  
val_mask_dir=(r'/users/hkomijani/Datasets/00 final to train/AV mask to 0,1,2,3 resized 896/val') 


# datagen part 
from tensorflow.keras.preprocessing.image import ImageDataGenerator

seed=40

train_image_datagen = ImageDataGenerator(  
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.05,
    zoom_range=0.2,
    horizontal_flip=True,
    vertical_flip=True,
    #brightness_range=(0.8, 1.2),
    fill_mode='nearest')  

## for masks
train_mask_datagen = ImageDataGenerator( 
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.05,
    zoom_range=0.2,
    horizontal_flip=True,
    vertical_flip=True,
    fill_mode='nearest')



train_image_generator = train_image_datagen.flow_from_directory(
    train_img_dir,
    target_size=(IMG_HEIGHT, IMG_WIDTH), 
    batch_size=7,  
    seed=seed, 
    color_mode='rgb', interpolation="bilinear",
    class_mode=None)  


train_mask_generator = train_mask_datagen.flow_from_directory(
    train_mask_dir,
    target_size=(IMG_HEIGHT, IMG_WIDTH), 
    batch_size=7, 
    seed=seed, 
    interpolation="nearest",
    color_mode='grayscale', # mask chon maghadire 0,1,2,3 dare hamon grayscale bayad bashe
    class_mode=None)  
    


# Combine images and masks into a single zip
train_dataset = tf.data.Dataset.zip((
    tf.data.Dataset.from_generator(lambda: train_image_generator, output_types=tf.float16, output_shapes=(None, IMG_HEIGHT, IMG_WIDTH,3)),
    tf.data.Dataset.from_generator(lambda: train_mask_generator, output_types=tf.float16, output_shapes=(None, IMG_HEIGHT, IMG_WIDTH,1))
))


#validation datagen

validation_image_datagen=ImageDataGenerator(rescale=1./255) # ro validation set hich augmentation nazadim

validation_image_generator = validation_image_datagen.flow_from_directory(
    val_img_dir,
    target_size=(IMG_HEIGHT, IMG_WIDTH),  
    batch_size=4, 
    seed=seed, 
    color_mode='rgb', interpolation="bilinear",
    class_mode=None)  



validation_mask_datagen=ImageDataGenerator() # ro validation chon maghadire 0,1,2,3 hast rescale=1./255 ro nadarim

validation_mask_generator = validation_mask_datagen.flow_from_directory(
    val_mask_dir,
    target_size=(IMG_HEIGHT, IMG_WIDTH),  
    batch_size=4, 
    seed=seed, 
    color_mode='grayscale', # mask chon maghadire 0,1,2,3 dare hamon grayscale bayad bashe  
    interpolation="nearest",
    class_mode=None)  

# Combine images and masks into a single zip
validation_dataset = tf.data.Dataset.zip((
    tf.data.Dataset.from_generator(lambda: validation_image_generator, output_types=tf.float16, output_shapes=(None, IMG_HEIGHT, IMG_WIDTH,3)),
    tf.data.Dataset.from_generator(lambda: validation_mask_generator, output_types=tf.float16, output_shapes=(None, IMG_HEIGHT, IMG_WIDTH,1))
))



##### loss function to be changed 

num_classes= 4 # including background bayad bashe

early_stopping = EarlyStopping( monitor='val_loss',  patience=6,  restore_best_weights=True)  


from loss_spare_categorical_focal_and_weighted_sparse_categorical_crossentorpy import loss_focal_plus_weighted_sparse_ce



model.compile(optimizer='adam', 
               loss = loss_focal_plus_weighted_sparse_ce( num_classes=4, class_weights=[0.3 , 0.5 , 0.5, 0.7], focal_weight=1.0, ce_weight=1.0, gamma=1.3,  alpha=0.65) , ############################### to be changed
               metrics = [ tf.keras.metrics.CategoricalAccuracy(name="accuracy"),  MeanIoU(num_classes=num_classes),  
                          DiceScore(num_classes=num_classes), MacroPrecision(num_classes=num_classes),  
			  MacroRecall(num_classes=num_classes), MacroF1(num_classes=num_classes), 
			  MacroSpecificity(num_classes=num_classes),  MacroAUC(num_classes=num_classes)] ) ##################### to be changed




model_history=model.fit(train_dataset, 
                        steps_per_epoch=270,     
                        epochs=40,              
                        validation_steps=12,  
                        shuffle=False,  ## keep False as data imagegen does the shuffeling itself
                        callbacks=[early_stopping],
                        validation_data=validation_dataset)



model.save('AV_unet_n10.keras')  
model.save('AV_unet_n10.h5') 


# Save model_history to a JSON file 
import json
with open('AV_unet_n10.json', 'w') as f:   
    json.dump(model_history.history, f, indent=1)

print("FINISHED")

