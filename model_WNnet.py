from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, UpSampling2D, concatenate, Conv2DTranspose, BatchNormalization, Dropout, Lambda

# reuse your U-Net as a block
def unet_block(inputs, num_outputs):

    # --- same as your model, but WITHOUT Input() ---

    f = [32, 64, 128, 256, 512] # half size because of OOM problem

    # Contraction
    c1 = Conv2D(f[0], (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(inputs)
    c1 = Dropout(0.1)(c1)
    c1 = Conv2D(f[0], (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(c1)
    p1 = MaxPooling2D((2, 2))(c1)
    
    c2 = Conv2D(f[1], (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(p1)
    c2 = Dropout(0.1)(c2)
    c2 = Conv2D(f[1], (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(c2)
    p2 = MaxPooling2D((2, 2))(c2)
     
    c3 = Conv2D(f[2], (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(p2)
    c3 = Dropout(0.2)(c3)
    c3 = Conv2D(f[2], (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(c3)
    p3 = MaxPooling2D((2, 2))(c3)
     
    c4 = Conv2D(f[3], (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(p3)
    c4 = Dropout(0.2)(c4)
    c4 = Conv2D(f[3], (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(c4)
    p4 = MaxPooling2D((2, 2))(c4)

    # Base
    c5 = Conv2D(f[4], (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(p4)
    c5 = Dropout(0.3)(c5)
    c5 = Conv2D(f[4], (3, 3), activation='relu', kernel_initializer='he_normal', padding='same')(c5)

    # Expansive
    u6 = Conv2DTranspose(f[3], (2, 2), strides=(2, 2), padding='same')(c5)
    u6 = concatenate([u6, c4])
    c6 = Conv2D(f[3], (3, 3), activation='relu', padding='same')(u6)
    c6 = Dropout(0.2)(c6)
    c6 = Conv2D(f[3], (3, 3), activation='relu', padding='same')(c6)

    u7 = Conv2DTranspose(f[2], (2, 2), strides=(2, 2), padding='same')(c6)
    u7 = concatenate([u7, c3])
    c7 = Conv2D(f[2], (3, 3), activation='relu', padding='same')(u7)
    c7 = Dropout(0.2)(c7)
    c7 = Conv2D(f[2], (3, 3), activation='relu', padding='same')(c7)

    u8 = Conv2DTranspose(f[1], (2, 2), strides=(2, 2), padding='same')(c7)
    u8 = concatenate([u8, c2])
    c8 = Conv2D(f[1], (3, 3), activation='relu', padding='same')(u8)
    c8 = Dropout(0.1)(c8)
    c8 = Conv2D(f[1], (3, 3), activation='relu', padding='same')(c8)

    u9 = Conv2DTranspose(f[0], (2, 2), strides=(2, 2), padding='same')(c8)
    u9 = concatenate([u9, c1])
    c9 = Conv2D(f[0], (3, 3), activation='relu', padding='same')(u9)
    c9 = Dropout(0.1)(c9)
    c9 = Conv2D(f[0], (3, 3), activation='relu', padding='same')(c9)

    outputs = Conv2D(num_outputs, (1, 1), activation='softmax')(c9)

    return outputs


# -------- W-NET --------
def wnet_model(num_outputs, IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS):

    inputs = Input((IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS))

    # First U-Net
    out1 = unet_block(inputs, num_outputs)

    # Optional: concatenate input + prediction
    merged = concatenate([inputs, out1])

    # Second U-Net (refinement)
    out2 = unet_block(merged, num_outputs)

    model = Model(inputs=inputs, outputs=out2)

    return model


'''
how to use:

from model_WNnet import wnet_model

model= wnet_model(num_outputs, IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS) 
'''